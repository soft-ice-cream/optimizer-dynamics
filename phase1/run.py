"""Paired 30-epoch startup study. Run from repository root: python -Bm phase1.run."""
import argparse
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import time
import torch
import torch.nn.functional as F
import train as m

B, N = m.B, m.STEPS*m.B
T = 30*m.STEPS
SEEDS = (4101,4102,4103,5101,5102,5103)
STATES = [''.join(v) for v in itertools.product('WP',repeat=3)]
ARMS = STATES + ['cold','swap','first','both','short','radam','relative','spectral']
CHECK = (32,225,675,6750)
DEV='cuda'

def lr(t,arm):
    """t counts updates completed."""
    if arm in ('cold','radam','relative','spectral'):
        return m.rate(t,0)
    if arm=='swap':
        return m.rate(t+161 if t<32 else t-161 if 161<=t<193 else t,1)
    if arm=='short' and t<225:
        return .001*min(1.,(t+1)/32)
    if (arm in ('both','first') and t==0) or (arm in ('both','PPP') and 1<=t<32):
        return .001
    return m.rate(t,1)

def groups(net):
    yes,no=[],[]
    for name,p in net.named_parameters():
        (yes if p.ndim>=2 and name not in ('pos','cls') else no).append(p)
    return [{'params':yes,'weight_decay':.05},{'params':no,'weight_decay':0.}]

def optimize(net,mode,rate):
    if mode=='radam':
        return torch.optim.RAdam(groups(net),lr=rate,betas=(.9,.999),
                                decoupled_weight_decay=True,foreach=True,capturable=True)
    return torch.optim.AdamW(groups(net),lr=rate,betas=(.9,.999),fused=True,capturable=True)

def norms(x,vec):
    if vec is None:
        return torch.linalg.vector_norm(x,dim=(1,2))
    # The probe is fixed for each block. fp32; no use of data RNG.
    u=vec
    for _ in range(2):
        w=F.normalize(torch.bmm(x,u),dim=1,eps=1e-20)
        u=F.normalize(torch.bmm(x.transpose(1,2),w),dim=1,eps=1e-20)
    return torch.linalg.vector_norm(torch.bmm(x,u),dim=(1,2))

class Engine:
    """One shared model, captured backward, separate update graphs. State reset after capture."""
    def __init__(self):
        torch.manual_seed(192)
        self.net=m.ViT().cuda()
        self.params=list(self.net.parameters())
        self.rate=torch.tensor(.001,device=DEV)
        self.opt=optimize(self.net,'adam',self.rate)
        self.rad=optimize(self.net,'radam',self.rate)
        self.x=torch.randn(B,3,32,32,device=DEV).contiguous(memory_format=torch.channels_last)
        self.y=torch.zeros(B,dtype=torch.long,device=DEV)
        buckets={}
        for p in self.opt.param_groups[0]['params']:
            buckets.setdefault(tuple(p.shape),[]).append(p)
        gen=torch.Generator(device=DEV).manual_seed(990001)
        self.blocks=[(ps,torch.randn(len(ps),ps[0][0].numel(),1,device=DEV,generator=gen))
                     for ps in buckets.values()]
        self.updates={}
        self.stats={}
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(4):
                self.backward()
                self.opt.step()
                self.rad.step()
            self.fwd=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.fwd,stream=self.stream):
                self.backward()
            for kind in ('adam','radam','relative','spectral'):
                self.update(kind)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=self.stream):
                    self.update(kind)
                self.updates[kind]=g
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()

    def backward(self):
        self.net.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            self.loss=F.cross_entropy(self.net(self.x),self.y,label_smoothing=.1)
        self.loss.backward()

    @torch.no_grad()
    def update(self,kind):
        if kind=='radam':
            self.rad.step()
            return
        if kind=='adam':
            self.opt.step()
            return
        prev=[torch.stack(ps) for ps,_ in self.blocks]
        self.opt.step()
        coeff=[]
        for (ps,vec),old in zip(self.blocks,prev):
            if kind=='relative':
                vec=None
            new=torch.stack(ps)
            diff=new-old*(1-.05*self.rate)
            c=(.004*norms(old.flatten(2),vec)/norms(diff.flatten(2),vec).clamp_min(1e-20)).clamp_max(1.)
            fixed=old+(new-old)*c.view(-1,*([1]*(old.ndim-1)))
            torch._foreach_copy_(ps,list(fixed.unbind()))
            coeff.append(c)
        self.stats[kind]=torch.cat(coeff)

    @torch.no_grad()
    def restore(self,theta,mm=None,vv=None,t=0,kind='adam'):
        o=self.rad if kind=='radam' else self.opt
        for j,p in enumerate(self.params):
            p.copy_(theta[j])
            s=o.state[p]
            s['step'].fill_(t)
            for name,v in [('exp_avg',mm),('exp_avg_sq',vv)]:
                if v is None:
                    s[name].zero_()
                else:
                    s[name].copy_(v[j])

    @torch.no_grad()
    def snapshot(self):
        return ([p.clone() for p in self.params],
                [self.opt.state[p]['exp_avg'].clone() for p in self.params],
                [self.opt.state[p]['exp_avg_sq'].clone() for p in self.params])

    def step(self,xy,rate,kind='adam'):
        self.x.copy_(xy[0])
        self.y.copy_(xy[1])
        self.rate.fill_(rate)
        self.fwd.replay()
        self.updates[kind].replay()

    @torch.no_grad()
    def logits(self,x):
        # No dropout, no batch statistics.
        with torch.autocast('cuda',torch.bfloat16):
            z=torch.cat([self.net(a) for a in x.split(B)]).float()
        return z-z.mean(dim=1,keepdim=True)

    def validate(self,x,y):
        z=self.logits(x)
        return F.cross_entropy(z,y).item(),(z.argmax(1)==y).float().mean().item()

def gen(seed):
    return torch.Generator(device=DEV).manual_seed(seed)

def stream(batch,seed):
    rng=gen(10000+seed)
    for _ in range(30):
        for i in torch.randperm(N,generator=rng,device=DEV).split(B):
            yield batch(i,rng)

def probe_data(batch,seed):
    r=gen(700000+seed)
    ids=torch.randperm(N,generator=r,device=DEV)
    probe=[batch(i,r) for i in ids[:B*2].split(B)]
    x,y=[torch.cat(p) for p in zip(*probe)]
    return x,y,ids[B*2:]

def loss_split(z,z0,y):
    z=z.double()
    mu=z.mean(0)
    M=F.cross_entropy(mu,y)
    mean=F.cross_entropy(z.flatten(0,1),y.repeat(len(z)))
    A=M-F.cross_entropy(z0.double(),y)
    D=(mu.softmax(-1)*(mu.log_softmax(-1)-z.log_softmax(-1))).sum(-1).mean()
    assert D.item()>=-1e-12 and abs((M+D-mean).item())<1e-10
    return dict(M=M.item(),A=A.item(),D=D.item(),score=mean.item())

@torch.no_grad()
def statecheck(engine,state):
    for p,w,a,b in zip(engine.params,*state):
        s=engine.opt.state[p]
        assert s['step'].item()==32
        assert torch.equal(p,w) and torch.equal(s['exp_avg'],a) and torch.equal(s['exp_avg_sq'],b)

def forecast(engine,batch,probe,seed,state):
    x,y,ids=probe
    engine.restore(*state,t=32)
    statecheck(engine,state)
    z0=engine.logits(x)
    zs,rel=[],[]
    with torch.no_grad():
        base=torch.stack([p.square().sum() for p in state[0]]).sum()
    for j in range(8):
        engine.restore(*state,t=32)
        rng=gen(800000+seed*10+j)
        ii=ids[torch.randperm(len(ids),device=DEV,generator=rng)[:8*B]]
        for t,i in enumerate(ii.split(B),32):
            engine.step(batch(i,rng),lr(t,'WWW'))
        zs.append(engine.logits(x))
        with torch.no_grad():
            dist=torch.stack([(p-q).square().sum() for p,q in zip(engine.params,state[0])]).sum()
            rel.append((dist/base).sqrt())
    return dict(**loss_split(torch.stack(zs),z0,y),rel=torch.stack(rel).mean().item(),
                ce0=F.cross_entropy(z0.double(),y).item())

def prefix(e,batch,init,probe,seed,arm):
    e.restore(init)
    it=stream(batch,seed)
    zs=[e.logits(probe[0])]
    timers=[torch.cuda.Event(enable_timing=True) for _ in range(64)]
    for t in range(32):
        timers[2*t].record()
        e.step(next(it),lr(t,arm))
        timers[2*t+1].record()
        zs.append(e.logits(probe[0]))
    z=torch.stack(zs)
    v=z.diff(dim=0).flatten(1)
    v=v-v.mean(0)
    ac=[float((v[k:]*v[:-k]).sum()/v.square().sum()) for k in range(1,17)]
    ce=[float(F.cross_entropy(a,probe[1])) for a in zs]
    torch.cuda.synchronize()
    secs=sum(a.elapsed_time(b) for a,b in zip(timers[::2],timers[1::2]))/1000
    return e.snapshot(),dict(ac=ac,ce=ce,seconds=secs)

def mix(prefixes,arm):
    return tuple(prefixes[k][j] for j,k in enumerate(arm))

def train(e,inputs,init,prefixes,stats,seed,arm,end):
    batch,x,y=inputs
    kind=arm if arm in e.updates else 'adam'
    it=stream(batch,seed)
    history=[]
    elapsed=0.
    start=0
    if arm in STATES:
        state=mix(prefixes,arm)
        e.restore(*state,t=32)
        statecheck(e,state)
        for _ in range(32):
            next(it)
        start=32
        elapsed=stats[arm[0]]['seconds']
        history.append([32,*e.validate(x,y),elapsed])
    else:
        e.restore(init,kind=kind)
    o=e.rad if kind=='radam' else e.opt
    losses=torch.empty(end,device=DEV)
    limited=torch.empty(end,device=DEV) if kind in e.stats else None
    torch.cuda.synchronize()
    begin=time.perf_counter()
    for t in range(start,end):
        e.step(next(it),lr(t,arm),kind)
        losses[t].copy_(e.loss.detach())
        if limited is not None:
            limited[t].copy_((e.stats[kind]<1.).float().mean())
        if (t+1)%225==0 or t+1 in (32,end):
            torch.cuda.synchronize()
            elapsed+=time.perf_counter()-begin
            val,acc=e.validate(x,y)
            if not math.isfinite(val) or not torch.isfinite(losses[start:t+1]).all().item():
                return dict(seed=seed,arm=arm,failed=t+1,history=history)
            history.append([t+1,val,acc,elapsed])
            if t+1 in (675,3375,6750):
                print(seed,arm,t+1,round(val,5),round(acc,4),round(elapsed,2),flush=True)
            begin=time.perf_counter()
    assert int(o.state[e.params[0]]['step'].item())==end
    return dict(seed=seed,arm=arm,history=history,
                clip_fraction=None if limited is None else [limited[:225].mean().item(),limited.mean().item()])

def initial(seed):
    torch.manual_seed(seed)
    return [p.detach().cuda() for p in m.ViT().parameters()]

def smoke(e,inputs):
    seed=4101
    init=initial(seed)
    batch,x,y=inputs
    for k in ('adam','spectral','relative','radam'):
        e.restore(init,kind=k)
        it=stream(batch,seed)
        torch.manual_seed(seed)
        reference=m.ViT().cuda()
        if k=='radam':
            opt=torch.optim.RAdam(groups(reference),lr=.001,betas=(.9,.999),decoupled_weight_decay=True,foreach=False)
        else:
            opt=torch.optim.AdamW(groups(reference),lr=.001,betas=(.9,.999),fused=True)
        diffs=[]
        for t in range(10):
            xy=next(it)
            r=lr(t,'cold' if k!='adam' else 'WWW')
            if k in ('adam','radam'):
                with torch.no_grad():
                    for p,q in zip(reference.parameters(),e.params):
                        p.copy_(q)
                        if t:
                            s=(e.rad if k=='radam' else e.opt).state[q]
                            for name in ('exp_avg','exp_avg_sq'):
                                opt.state[p][name].copy_(s[name])
                for g in opt.param_groups:
                    g['lr']=r
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',torch.bfloat16):
                    loss=F.cross_entropy(reference(xy[0]),xy[1],label_smoothing=.1)
                loss.backward()
                # Replay the graph gradient in eager optimizer to isolate optimizer differences.
            e.step(xy,r,k)
            if k in ('adam','radam'):
                torch.testing.assert_close(loss,e.loss,atol=2.e-5,rtol=2.e-5)
                for p,q in zip(reference.parameters(),e.params):
                    p.grad=q.grad
                opt.step()
                diffs.append(max(float((p-q).abs().max().detach()) for p,q in zip(reference.parameters(),e.params)))
        print('smoke',k,e.validate(x[:B],y[:B]),diffs or float(e.stats[k].mean()),flush=True)
        assert max(diffs or [0])<5e-6
    for arm in ['WWW','PPP']:
        run=train(e,inputs,init,{}, {},seed,'cold' if arm=='PPP' else 'first',225)
        print(run,flush=True)

def write(path,obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8') as out:
        json.dump(obj,out,allow_nan=False,separators=(',',':'))
        out.write('\n')
    tmp.replace(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path('phase1/data'))
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    inputs=m.data()
    e=Engine()
    if args.smoke:
        return smoke(e,inputs)
    args.out.mkdir(parents=True,exist_ok=True)
    meta=dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),python=platform.python_version(),
              engine=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              train=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest())
    print(meta,flush=True)
    for seed in args.seeds:
        j=SEEDS.index(seed)
        out=args.out/f'{seed}.json'
        if out.exists() and len(json.loads(out.read_text())['runs'])==len(ARMS):
            continue
        init=initial(seed)
        probe=probe_data(inputs[0],seed)
        prefixes,stats={},{}
        for arm in ('W','P'):
            prefixes[arm],stats[arm]=prefix(e,inputs[0],init,probe,seed,arm*3)
        pred={s:forecast(e,inputs[0],probe,seed,mix(prefixes,s)) for s in STATES}
        res=dict(seed=seed,metadata=meta,prefix=stats,pred=pred,runs={})
        if out.exists():
            prev=json.loads(out.read_text())
            assert prev['metadata']==meta
            # GPU arithmetic can be nondeterministic. Never mix newly generated prefixes with stored branches.
            raise RuntimeError('Partial seed: preserve previous file separately and restart whole seed')
        write(out,res)
        print('forecasts frozen',seed,flush=True)
        off=(j*5)%len(ARMS)
        for arm in ARMS[off:]+ARMS[:off]:
            res['runs'][arm]=train(e,inputs,init,prefixes,stats,seed,arm,T)
            write(out,res)
        del prefixes,init,probe
        gc.collect()

if __name__=='__main__':
    main()
