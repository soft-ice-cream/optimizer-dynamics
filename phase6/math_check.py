"""V3 preflight, real runner paths only. Never starts the trajectory grid."""
import argparse, copy, math, time
from . import runner as r
from .scoring import endpoint,summarize,wins
import torch
from torch import nn
from phase1.run import groups as reference_groups

def permutation():
    chunks=r.epoch_indices(torch.Generator(device='cuda').manual_seed(919))
    ids=torch.cat(chunks).tolist()
    assert len(chunks)==225 and all(len(x)==200 for x in chunks)
    assert len(ids)==45000 and len(set(ids))==45000 and min(ids)==0 and max(ids)==44999
    assert all(r.eta(t,.001)==r.train.rate(t-1,False) for t in range(1,6751))
    return len(ids)

def grouping(e,batch):
    e.reset(321)
    assert len(e.net.blocks)==12
    buckets=r.groups(e.net)
    assert len(buckets)==5
    flat=[p for items in buckets.values() for _,p,_ in items]
    assert len(flat)==len(set(flat))==len(list(e.net.parameters()))
    assert sum(p.numel() for p in flat)==sum(p.numel() for p in e.net.parameters())
    ref={p:b['weight_decay'] for b in reference_groups(e.net) for p in b['params']}
    ln={p for mod in e.net.modules() if isinstance(mod,nn.LayerNorm) for p in mod.parameters()}
    assert len(ln)==50 and ln<={p for _,p,_ in buckets['norm_head']}
    for key,items in buckets.items():
        for name,p,decay in items:
            assert decay==ref[p]
            if key in ('attn','mlp'): assert p not in ln
            if '.ff.0.' in name: assert key=='norm_head'
    assert e.sizes[-1]==11530
    _,cache=next(r.stream(batch,torch.Generator(device='cuda').manual_seed(10321)))
    theta=e.theta.clone()
    row=e.step(cache,1,.003,method='Cold-AdamW')
    assert row['r_raw']['norm_head']<.005 and .10<row['r_raw']['embed_tokens']<.25
    assert all(x==0. for x in row['c'].values())
    # Independently reconstruct on CPU in float64 from the actual gradient.
    g=e.g.cpu().double()
    for name,x,old in zip(r.GROUPS,g.split(e.sizes),theta.cpu().double().split(e.sizes)):
        raw=.003*x/(x.abs()+1e-8)
        expected=raw.norm()/old.norm().clamp_min(1e-3)
        assert math.isclose(row['r_raw'][name],expected.item(),rel_tol=2e-6)
        assert math.isclose(row['chi'][name],(x*x/(x*x+1e-16)).mean().item(),rel_tol=2e-6)
    return dict(sizes=e.sizes,r_raw=row['r_raw'],cosine=row['c'])

def official():
    errors={}
    for method,cls in ((r.COLD,torch.optim.AdamW),(r.RAD,torch.optim.RAdam)):
        torch.manual_seed(871)
        net=nn.Linear(7,3)
        other=copy.deepcopy(net)
        opt=cls([dict(params=[other.weight],weight_decay=.05),dict(params=[other.bias],weight_decay=0.)],
                lr=.003,betas=(.9,.999),eps=1e-8,foreach=False,
                **({'decoupled_weight_decay':True} if method==r.RAD else {}))
        m=[torch.zeros_like(x) for x in net.parameters()]
        v=[torch.zeros_like(x) for x in net.parameters()]
        diffs=[]
        for t in range(1,11):
            x,y=torch.randn(9,7),torch.randn(9,3)
            for model in (net,other):
                model.zero_grad(set_to_none=True)
                (model(x)-y).square().mean().backward()
            u,eff,decay_lr,_,_=r.action(method,t,.003,r.Feedback(),0.)
            assert (u is None)==(method==r.RAD and t<=5)
            for i,p in enumerate(net.parameters()):
                m[i],mh,vh,pre,adam=r.moments(p.grad,m[i],v[i],t)
                r.update(p,mh,adam,.05 if i==0 else 0.,eff,decay_lr,u is None)
            opt.step()
            diff=max((a.detach()-b.detach()).abs().max().item() for a,b in zip(net.parameters(),other.parameters()))
            assert diff<1e-6,(method,t,diff)
            diffs.append(diff)
        errors[method]=diffs
    return errors

def taylor():
    x=torch.tensor([3.,-2.],dtype=torch.float64)
    d=torch.tensor([.01,-.02],dtype=torch.float64)
    def L(a): return a.square().sum()/2
    errors=[]
    for xi in (.01,.001,.0001):
        q=x+xi*d
        diag=r.probe(L(x),L(q),x,x,q,torch.ones_like(x),x)
        errors.append(abs((diag['L_after']-diag['L_before'])/(xi*x.dot(d).item())-1))
        assert abs(diag['R2']-.5*xi**2*d.dot(d).item())<2e-14
    assert errors[-1]<1e-6 and all(8<a/b<12 for a,b in zip(errors,errors[1:])),errors
    q=x+torch.tensor([.25,.375],dtype=x.dtype)
    diag=r.probe(L(x),L(q),x,x,q,torch.ones_like(x),x)
    assert diag['delta_L1']==0 and diag['E1']==.25*diag['B1']>0
    assert math.isfinite(diag['nu_tilde']) and abs(diag['nu_tilde'])<1
    return dict(errors=errors,orthogonal=diag)

def invariance(e,batch):
    start=time.monotonic()
    for method in ('Cold-AdamW','ClosedLoop-SC'):
        e.reset(777)
        rng=torch.Generator(device='cuda').manual_seed(10777)
        stream=r.stream(batch,rng)
        if method==r.COLD: indices=[]
        for t in range(1,31):
            ids,cache=next(stream)
            if method==r.COLD: indices.append(ids.clone())
            else: assert torch.equal(ids,indices[t-1])
            state=rng.get_state()
            oldm=e.m.clone() if t==2 else None
            row=e.step(cache,t,.003,method=method,diagnose=False,force=(method!=r.COLD))
            assert torch.equal(state,rng.get_state()) and row['u_applied']==1.
            assert (row['probe'] is None)==(method==r.COLD)
            if t==2:
                p=1/((e.v.double()/(1-.999**t)).sqrt()+1e-8)
                for k,a,b in zip(r.GROUPS,(p*oldm).split(e.sizes),(p*e.g).split(e.sizes)):
                    assert abs(row['c'][k]-(a.dot(b)/(a.norm()*b.norm()+1e-12)).item())<1e-6
        if method==r.COLD:
            snap=[a.clone() for a in (e.theta,e.m,e.v)]
            rng_end=rng.get_state()
        else:
            assert e.ctrl.count==30 and torch.equal(rng_end,rng.get_state())
            diffs=[(a-b).abs().max().item() for a,b in zip(snap,(e.theta,e.m,e.v))]
            assert diffs==[0.,0.,0.] and not any(r.flags().values()),diffs
    return dict(max_abs_diff=diffs,probes=e.ctrl.count,seconds=time.monotonic()-start,tf32=r.flags())

def fixed():
    feedback=r.Feedback()
    k=400.
    x=torch.tensor([1.,2.],dtype=torch.float64)
    gains=[]
    # Quadratic with d = -grad and identity preconditioner. K=k/2 exactly.
    for t in range(1,13):
        u,eff,*_=r.action('ClosedLoop-SC',t,.002,feedback,.001)
        gains.append(u)
        y=x-eff*k*x
        d=r.probe(k*x.dot(x)/2,k*y.dot(y)/2,k*x,x,y,torch.ones_like(x),x)
        assert feedback.trigger(t,.002,.001,1.)
        feedback.observe(t,d['nu_tilde'],eff)
        assert abs(feedback.bar-k/2)<1e-9
        x=y
    assert gains[0]==1 and max(abs(v-.75) for v in gains[1:])<1e-10
    f=r.Feedback()
    f.observe(1,.4,.001)
    f.observe(2,.6,.001)
    assert f.bar==500
    f.observe(22,.1,.001)
    assert abs(f.bar-(100+400*.95**20))<1e-9
    f.prev_eta=.001
    f.prev_r=.002
    assert f.trigger(33,.003,.004,5.)==['jump','chi','r']
    f.count=500
    assert not f.trigger(52,.01,.1,50)
    def fail(ce):
        return dict(diverged=True,val=[dict(step=32,ce=ce,acc=.1),dict(step=225,ce=math.nan,acc=math.nan)])
    a,b=fail(.75),fail(3.)
    c=dict(diverged=False,val=[dict(step=6750,ce=.5,acc=.8)])
    result=summarize([a,b,c])
    assert endpoint(a)==(math.log(10),.1,False) and endpoint(b)==(3.,.1,False)
    assert result['n']==3 and result['survived']==1 and abs(result['mean_ce']-(math.log(10)+3.5)/3)<1e-12
    assert wins(c,a) and not wins(a,b) and not wins(b,a)
    return dict(gains=gains,bar=feedback.bar,synthetic=result)

def tests():
    r.configure()
    r.check()
    stamp=r.stamp()
    batch,_,_=r.train.data()
    e=r.Engine()
    passed={}
    for func,args in [(permutation,()),(grouping,(e,batch)),(official,()),(taylor,()),(invariance,(e,batch)),(fixed,())]:
        passed[func.__name__]=func(*args)
        print('PASS',func.__name__,passed[func.__name__],flush=True)
    assert stamp==r.stamp()
    r.atomic(r.OUT/'tests.json',dict(stamp=stamp,passed=passed,torch=str(torch.__version__)))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true',required=True)
    parser.parse_args()
    tests()
