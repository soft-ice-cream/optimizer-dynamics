"""Phase 6 v3. The only production entry point is --clean16 (stop 1)."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse, hashlib, itertools, json, math, time
from dataclasses import dataclass, asdict
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import train
from .preserve import HERE, ROOT, OUT, sha, check

FIT=HERE/'records'/'fit'
CACHE=HERE/'resume_v3'
CHECKPOINTS=HERE/'states32'
N,B,MICRO,T=45000,200,25,6750
CHECKS=(1,32,225,675,1125,2250,4500,T)
GROUPS=('embed_tokens','patch_embed','attn','mlp','norm_head')
COLD,WARM,RAD,PROTO='Cold-AdamW','Warm225-AdamW','RAdam','ClosedLoop-SC-proto'
METHODS=(COLD,WARM,RAD,PROTO)
GRID=list(itertools.product((7501,7502),(.001,.003),METHODS))
RULE=dict(nu_star=.30,r_star=.006,lambda_step=.05,u_min=.0001)
def configure():
    if not __debug__: raise RuntimeError('Assertions must be enabled')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    os.environ['CIFAR_HOME']=str(HERE/'data')
    assert not any(flags().values())

def flags():
    return dict(matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)

def stamp():
    return {p.name:sha(p) for p in [HERE/'runner.py',HERE/'math_check.py',HERE/'PLAN_v3.md',
                                   ROOT/'train.py',HERE/'scoring.py']}
def atomic(path,x):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(x,allow_nan=False,ensure_ascii=False),encoding='utf8')
    tmp.replace(path)

def checkpoint(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)

def tag(seed,top,method):
    assert (seed,top,method) in GRID
    return f'v3_{seed}_{method}_{top:g}'

def eta(t,top):
    assert 1<=t<=T
    return top if t<=225 else train.rate(t-1,False)*(top/.001)

def epoch_indices(rng):
    return torch.randperm(N,device=rng.device,generator=rng).split(B)

def stream(batch,rng):
    for ids in epoch_indices(rng):
        x,y=batch(ids,rng)
        yield ids,list(zip(x.split(MICRO),y.split(MICRO)))

def groups(net):
    parents=dict(net.named_modules())
    buckets={name:[] for name in GROUPS}
    for name,p in net.named_parameters():
        if not p.requires_grad: continue
        parent=parents[name.rpartition('.')[0]]
        if isinstance(parent,nn.LayerNorm) or name.startswith('head.'): key='norm_head'
        elif name in ('pos','cls'): key='embed_tokens'
        elif name.startswith('patch.'): key='patch_embed'
        elif name.startswith('blocks.') and ('.qkv.' in name or '.proj.' in name): key='attn'
        elif name.startswith('blocks.') and '.ff.' in name: key='mlp'
        else: raise ValueError(name)
        decay=.05 if p.ndim>=2 and name not in ('pos','cls') else 0.
        buckets[key].append((name,p,decay))
    all_p=[p for bucket in buckets.values() for _,p,_ in bucket]
    assert all(buckets.values()) and len(set(all_p))==len(all_p)
    assert set(all_p)=={p for p in net.parameters() if p.requires_grad}
    return buckets

def rect(t):
    rho=1999-2*t*.999**t/(1-.999**t)
    return math.sqrt((rho-4)*(rho-2)*1999/(1995*1997*rho)) if rho>5 else None

@dataclass
class Feedback:
    bar:float=0.
    last:int=0
    count:int=0
    prev_r:float=0.
    prev_eta:float=0.

    def gain(self,base,r):
        trust=RULE['r_star']/(r+1e-12)
        curv=RULE['nu_star']/(base*self.bar+1e-12) if self.bar>0 else 1.
        return max(RULE['u_min'],min(1.,trust,curv)),trust,curv

    def trigger(self,t,base,r,chi):
        reasons=[]
        if t<=32: reasons.append('startup')
        else:
            if (t-32)%20==0: reasons.append('periodic')
            if base>1.15*self.prev_eta: reasons.append('jump')
            if chi>4.: reasons.append('chi')
            if r>1.5*self.prev_r: reasons.append('r')
        self.prev_eta,self.prev_r=base,r
        return reasons if self.count<500 else []

    def observe(self,t,nu,eff):
        assert eff>1e-10 and self.count<500 and t>self.last
        k=min(5.,max(0.,nu))/eff
        a=1. if t==1 else (.5 if k>self.bar else 1.-(1.-RULE['lambda_step'])**(t-self.last))
        self.bar=(1-a)*self.bar+a*k
        self.last=t
        self.count+=1
        return k

@torch.no_grad()
def moments(g,m,v,t):
    # Preserve old m through the cosine calculation. Optimizer arithmetic is FP32.
    v.mul_(.999).addcmul_(g,g,value=.001)
    vh=v/(1-.999**t)
    p=(vh.sqrt()+1e-8).reciprocal()
    new_m=torch.lerp(m,g,.1)
    mh=new_m/(1-.9**t)
    return new_m,mh,vh,p,mh*p

@torch.no_grad()
def macro(theta,g,old_m,vh,p,adam,base,t,sizes):
    def reduce(x):
        return torch.stack([a.sum(dtype=torch.float64) for a in x.split(sizes)])
    def norm(x):
        return torch.stack([torch.linalg.vector_norm(a,dtype=torch.float64) for a in x.split(sizes)])
    r=norm(-base*adam)/norm(theta).clamp_min(1e-3)
    chi=torch.stack([a.mean(dtype=torch.float64) for a in (g.square()/(vh+1e-16)).split(sizes)])
    if t==1: c=torch.zeros_like(r)
    else:
        a,b=(p*old_m).double(),(p*g).double()
        c=reduce(a*b)/(norm(a)*norm(b)+1e-12)
    return torch.stack((r,chi,c))

def action(method,t,base,control,r,force=False):
    u,trust,curv=control.gain(base,r)
    if method==COLD: u=1.
    elif method==WARM: u=min(t/225.,1.)
    elif method==RAD: u=rect(t)
    elif method in (PROTO,'ClosedLoop-SC'):
        if force: u=1.
    else: raise ValueError(method)
    # RAdam uses base LR for decoupled decay; rectification scales only the random step.
    eff=base*(1. if u is None else u)
    return u,eff,(base if method==RAD else eff),trust,curv

@torch.no_grad()
def update(theta,mh,adam,wd,eff,decay_lr,unrectified):
    decayed=theta*(1.-decay_lr*wd)
    theta.copy_(decayed).add_(mh if unrectified else adam,alpha=-eff)
    return decayed

@torch.no_grad()
def probe(before,after,g,old,new,p,decayed):
    g,p=g.double(),p.double()
    delta=new.double()-old.double()
    stoch=new.double()-decayed.double()
    d1=(g*delta).sum()
    b1=(p*g.square()).sum().sqrt()*(stoch.square()/p).sum().sqrt()
    e1=torch.maximum(d1.abs(),b1*.25).clamp_min(1e-12)
    rem=after.double()-before.double()-d1
    values=torch.stack((before.double(),after.double(),d1,rem,b1,e1,rem/e1))
    return dict(zip(('L_before','L_after','delta_L1','R2','B1','E1','nu_tilde'),values.tolist()))

class Engine:
    """One captured 25-image microstep, replayed eight times, with fixed gradient storage."""
    def __init__(self):
        self.net=train.ViT().cuda().train()
        buckets=groups(self.net)
        self.sizes=[sum(p.numel() for _,p,_ in items) for items in buckets.values()]
        self.items=[item for items in buckets.values() for item in items]
        self.theta=torch.empty(sum(self.sizes),device='cuda')
        self.m,self.v,self.wd,self.g=[torch.zeros_like(self.theta) for _ in range(4)]
        i=0
        for _,p,decay in self.items:
            j=i+p.numel()
            p.data=self.theta[i:j].view_as(p)
            p.grad=self.g[i:j].view_as(p)
            self.wd[i:j].fill_(decay)
            i=j
        self.x=torch.zeros(MICRO,3,32,32,device='cuda').contiguous(memory_format=torch.channels_last)
        self.y=torch.zeros(MICRO,dtype=torch.long,device='cuda')
        self.loss=torch.zeros((),device='cuda',dtype=torch.float64)
        self.theta.zero_()
        self.graphs={}
        stream_=torch.cuda.Stream()
        stream_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream_):
            for fun in (self.backward,self.measure,self.validation):
                for _ in range(3): fun()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream_): fun()
                self.graphs[fun.__name__]=graph
        torch.cuda.current_stream().wait_stream(stream_)
        torch.cuda.synchronize()

    def backward(self):
        logits=self.net(self.x)
        self.loss.add_(F.cross_entropy(logits.detach().double(),self.y,label_smoothing=.1)/8)
        (F.cross_entropy(logits,self.y,label_smoothing=.1)/8).backward()

    @torch.no_grad()
    def measure(self):
        self.loss.add_(F.cross_entropy(self.net(self.x).double(),self.y,label_smoothing=.1)/8)

    @torch.no_grad()
    def validation(self):
        logits64=self.net(self.x).to(torch.float64)
        self.valid_loss=F.cross_entropy(logits64,self.y,label_smoothing=0.,reduction='sum')
        self.correct=(logits64.argmax(1)==self.y).sum()

    @torch.no_grad()
    def reset(self,seed):
        torch.manual_seed(seed)
        init=dict(train.ViT().named_parameters())
        for name,p,_ in self.items: p.copy_(init[name])
        self.m.zero_()
        self.v.zero_()
        self.g.zero_()
        self.ctrl=Feedback()

    def replay(self,kind,x,y):
        self.x.copy_(x)
        self.y.copy_(y)
        self.graphs[kind].replay()

    @torch.no_grad()
    def evaluate(self,x,y):
        assert len(y)==len(x)==5000
        total=self.loss.new_zeros(())
        n=y.new_zeros(())
        for a,b in zip(x.split(MICRO),y.split(MICRO)):
            self.replay('validation',a,b)
            total.add_(self.valid_loss)
            n.add_(self.correct)
        return dict(ce=total.item()/5000,acc=n.item()/5000)

    @torch.no_grad()
    def step(self,batches,t,top,method,diagnose=True,force=False):
        assert len(batches)==8 and all(len(x)==len(y)==25 for x,y in batches)
        base=eta(t,top)
        self.g.zero_()
        self.loss.zero_()
        for x,y in batches: self.replay('backward',x,y)
        before=self.loss.clone()
        m1,mh,vh,p,adam=moments(self.g,self.m,self.v,t)
        stats=macro(self.theta,self.g,self.m,vh,p,adam,base,t,self.sizes)
        self.m.copy_(m1)
        rr,ch,cc=stats.tolist()
        r=max(rr)
        if not all(math.isfinite(x) for a in (rr,ch,cc) for x in a):
            raise FloatingPointError('nonfinite state')
        u,eff,decay_lr,trust,curv=action(method,t,base,self.ctrl,r,force)
        reasons=self.ctrl.trigger(t,base,r,max(ch))
        use=(diagnose or method in (PROTO,'ClosedLoop-SC')) and bool(reasons) and eff>1e-10
        old=self.theta.clone() if use else None
        update(self.theta,mh,adam,self.wd,eff,decay_lr,u is None)
        row=dict(step=t,eta_base=base,eta_eff=eff,decay_lr=decay_lr,u_applied=u,
                 unrectified=u is None,r_raw=dict(zip(GROUPS,rr)),chi=dict(zip(GROUPS,ch)),
                 c=dict(zip(GROUPS,cc)),kappa=(1-.999**t)/.001,K_prev=self.ctrl.bar,
                 u_trust=trust,u_curv=curv,probe=None)
        if use:
            self.loss.zero_()
            for x,y in batches: self.replay('measure',x,y)
            # Remove analytical weight decay in FP64 from the stored FP32 endpoint.
            decayed=old.double()*(1.-decay_lr*self.wd.ne(0).double()*.05)
            diag=probe(before,self.loss,self.g,old,self.theta,p,decayed)
            if not all(math.isfinite(x) for x in diag.values()):
                raise FloatingPointError('probe')
            diag['K']=self.ctrl.observe(t,diag['nu_tilde'],eff)
            diag['reasons']=reasons
            row['probe']=diag
        loss,ok=torch.stack((before,torch.isfinite(self.theta).all().double())).tolist()
        if not ok or not math.isfinite(loss): raise FloatingPointError('nonfinite training')
        row.update(loss=loss,K_bar=self.ctrl.bar,nprobe=self.ctrl.count)
        return row

    def snapshot(self,rng):
        return dict(theta=self.theta.cpu(),m=self.m.cpu(),v=self.v.cpu(),
                    control=asdict(self.ctrl),rng=rng.get_state(),layout=[x[0] for x in self.items])

    def restore(self,s,rng):
        assert s['layout']==[x[0] for x in self.items]
        for key in ('theta','m','v'): getattr(self,key).copy_(s[key])
        self.ctrl=Feedback(**s['control'])
        rng.set_state(s['rng'])

def one(engine,data,key,stamp0):
    seed,top,method=key
    name=tag(*key)
    path=FIT/(name+'.json')
    if path.exists():
        rec=json.loads(path.read_bytes())
        assert rec['stamp']==stamp0 and (rec['steps']==T or rec['diverged'])
        print('already complete',name,flush=True)
        return
    batch,vx,vy=data
    engine.reset(seed)
    rng=torch.Generator(device='cuda').manual_seed(10000+seed)
    rec=dict(seed=seed,eta_max=top,method=method,stamp=stamp0,tf32=flags(),dtype='float32',
             torch=str(torch.__version__),device=torch.cuda.get_device_name(),micro=[8,25],
             group_sizes=dict(zip(GROUPS,engine.sizes)),config=RULE if method==PROTO else None,
             steps=0,trajectory=[],val=[],epochs=[],diverged=False,runtime_s=0.)
    pending=CACHE/(name+'.pt')
    if pending.exists():
        saved=torch.load(pending,map_location='cpu',weights_only=True)
        rec=saved['record']
        assert rec['stamp']==stamp0 and rec['steps']==225*len(rec['epochs'])
        engine.restore(saved['state'],rng)
        del saved
    print('begin',name,'from',rec['steps'],flush=True)
    start=time.monotonic()
    offset=rec['runtime_s']
    for epoch in range(len(rec['epochs']),30):
        ids_epoch=[]
        for ids,cache in stream(batch,rng):
            t=rec['steps']+1
            ids_epoch.append(ids)
            try:
                row=engine.step(cache,t,top,method)
                if t in CHECKS:
                    v=engine.evaluate(vx,vy)
                    if not math.isfinite(v['ce']): raise FloatingPointError('validation')
                    rec['val'].append(dict(step=t,**v))
                    print(name,t,v,'u',row['u_applied'],'probes',row['nprobe'],flush=True)
            except FloatingPointError as exc:
                rec.update(diverged=True,failure_step=t,error=str(exc))
                break
            rec['trajectory'].append(row)
            rec['steps']=t
            if t==32 and method in (COLD,WARM):
                checkpoint(CHECKPOINTS/(name+'.pt'),dict(state=engine.snapshot(rng),
                           permutation=ids_epoch[0]._base.cpu(),step=t,stamp=stamp0))
            if t%50==0 or t in CHECKS:
                atomic(OUT/'progress.json',dict(run=name,step=t,completed=len(list(FIT.glob('v3_*.json'))),
                       elapsed=offset+time.monotonic()-start,probes=row['nprobe'],last_val=rec['val'][-1]))
        if rec['diverged']: break
        ids=torch.cat(ids_epoch).cpu()
        assert torch.equal(ids.sort().values,torch.arange(N))
        rec['epochs'].append(dict(indices_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                            rng_sha256=hashlib.sha256(rng.get_state().numpy().tobytes()).hexdigest()))
        rec['runtime_s']=offset+time.monotonic()-start
        if (epoch+1)%5==0 and epoch<29:
            checkpoint(pending,dict(record=rec,state=engine.snapshot(rng)))
        print(name,epoch+1,'epochs',round(rec['runtime_s'],2),'s',flush=True)
    rec['runtime_s']=offset+time.monotonic()-start
    atomic(path,rec)
    if pending.exists(): pending.unlink()
    print('done',name,rec['steps'],flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--clean16',action='store_true',required=True)
    parser.parse_args()
    configure()
    check()
    stamp0=stamp()
    tests=json.loads((OUT/'tests.json').read_bytes())
    if tests['stamp']!=stamp0 or len(tests['passed'])!=6:
        raise RuntimeError('Run six production tests first')
    allowed={tag(*key)+'.json' for key in GRID}
    assert len(allowed)==16 and not (HERE/'frozen_config.json').exists()
    assert all(p.name in allowed for p in FIT.glob('*.json'))
    data=train.data()
    engine=Engine()
    for key in GRID:
        assert stamp()==stamp0
        one(engine,data,key,stamp0)
    atomic(OUT/'progress.json',dict(completed=16,status='training stopped'))
    print('STOP 1: training finished',flush=True)

if __name__=='__main__': main()
