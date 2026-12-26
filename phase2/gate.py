"""Short impulse response of the actual AdamW map. No fixed-Hessian assumption."""
import argparse
from pathlib import Path
import os
import json
import math
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.func import functional_call, jvp
import train as model
from phase1.run import B, N, groups, lr
from phase1.cpu import step

B1, B2, EPS = .9, .999, 1e-8
MODES = ('full','external','fixed')


def tangent(state, dg, m, v, g, wd, t, eta, mode, v0):
    # m,v are the actual raw moments AFTER the nominal update; dm,dv are pre-step.
    dq,dm,dv=state
    dm = B1*dm + (1-B1)*dg
    dv = B2*dv + (2*(1-B2))*g*dg if mode=='full' else torch.zeros_like(v)
    c1,c2=1-B1**t,1-B2**t
    if mode=='fixed':
        eta=lr(32,'WWW')
        c1,c2=1-B1**33,1-B2**33
        v=v0
    root=(v/c2).sqrt()
    droot=torch.where(root==0,0.,(dv/c2)/(2*root))
    du=(dm - m*(droot/(root+EPS)))/(c1*(root+EPS))
    return ((1-eta*wd)*dq - eta*du,dm,dv)


def check():
    # Autodifferentiate a distinct dense nonlinear three-coordinate problem.
    torch.manual_seed(33)
    dtype=torch.float64
    q,m,v=[torch.randn(3,dtype=dtype) for _ in range(3)]
    v=v.square()+.1
    mat=torch.randn(3,3,dtype=dtype)
    b=torch.randn(3,dtype=dtype)
    wd=.05
    h=tuple(torch.randn(3,dtype=dtype) for _ in range(3))
    init=(q,m,v)
    def grad(z):
        return mat.T@torch.tanh(mat@z-b)
    def mapping(state,t):
        x,a,c=state
        g=grad(x)
        a=B1*a+(1-B1)*g
        c=B2*c+(1-B2)*g.square()
        rate=lr(t-1,'WWW')
        x=(1-rate*wd)*x-rate*(a/(1-B1**t))/((c/(1-B2**t)).sqrt()+EPS)
        return x,a,c
    def unroll(state):
        for t in range(33,49):
            state=mapping(state,t)
        return state
    _,expected=jvp(unroll,(init,),(h,))
    state=init
    for t in range(33,49):
        g,dg=jvp(grad,(state[0],),(h[0],))
        state=mapping(state,t)
        h=tangent(h,dg,state[1],state[2],g,wd,t,lr(t-1,'WWW'),'full',None)
    err=max((a-b).abs().max().item() for a,b in zip(h,expected,strict=True))
    assert err<1e-11,err
    return err


def grads(net,xy,vectors):
    params=list(net.parameters())
    total=[torch.zeros_like(p) for p in params]
    actions={k:[torch.zeros_like(p) for p in params] for k in vectors}
    for x,y in zip(xy[0].split(25),xy[1].split(25),strict=True):
        loss=F.cross_entropy(net(x),y,label_smoothing=.1)*(len(x)/B)
        g=torch.autograd.grad(loss,params,create_graph=bool(vectors))
        torch._foreach_add_(total,[a.detach() for a in g])
        for i,(k,u) in enumerate(vectors.items()):
            dg=torch.autograd.grad(g,params,grad_outputs=u,retain_graph=i+1<len(vectors))
            torch._foreach_add_(actions[k],list(dg))
        del g,loss
    return total,actions


@torch.no_grad()
def read(net,probe,delta):
    names=tuple(dict(net.named_parameters()))
    def f(weights):
        y=functional_call(net,dict(zip(names,weights,strict=True)),(probe,),strict=True)
        return y-y.mean(-1,keepdim=True)
    _,z=jvp(f,(tuple(p.detach() for p in net.parameters()),),(tuple(delta),))
    return z.double()


def compare(full,approx):
    a=full.flatten()
    b=approx.flatten()
    assert a.norm()>0 and b.norm()>0
    corr=(a@b)/(a.norm()*b.norm())
    scale=(a@b).clamp_min(0)/(b@b)
    return dict(relative=float((a-b).norm()/a.norm()),shape=float((a-scale*b).norm()/a.norm()),
                power_ratio=float((b@b)/(a@a)),cosine=float(corr),scale=float(scale))


def impulse(seed,arm,batch):
    torch.manual_seed(seed)
    net=model.ViT()
    opt=torch.optim.AdamW(groups(net),lr=.001,betas=(B1,B2),foreach=False)
    decay={id(p):g['weight_decay'] for g in opt.param_groups for p in g['params']}
    rng=torch.Generator().manual_seed(seed+10000)
    order=torch.randperm(N,generator=rng)
    for n,ii in enumerate(order[:32*B].split(B)):
        step(net,opt,batch(ii,rng),lr(n,arm))
    # Disjoint from the 48 actual batches. The pulse is a gradient at the logging state.
    other=torch.Generator().manual_seed(1100000+seed)
    ids=order[48*B:51*B].split(B)
    g1,_=grads(net,batch(ids[0],other),{})
    g2,_=grads(net,batch(ids[1],other),{})
    force=[(u-v)/math.sqrt(2) for u,v in zip(g1,g2,strict=True)]
    probe=batch(ids[2],other)[0][:50]
    del g1,g2
    ps=list(net.parameters())
    initial=[tuple(torch.zeros_like(p) for _ in range(3)) for p in ps]
    variations={k:initial for k in MODES}
    metrics={}
    for t,ii in enumerate(order[32*B:48*B].split(B),33):
        rate=lr(t-1,'WWW')
        vectors={} if t==33 else {k:[v[0] for v in path] for k,path in variations.items()}
        g,action=grads(net,batch(ii,rng),vectors)
        if t==33:
            action={k:force for k in MODES}
        for group in opt.param_groups:
            group['lr']=rate
        for w,d in zip(ps,g,strict=True):
            w.grad=d
        opt.step()
        if t==33:
            v0=[opt.state[p]['exp_avg_sq'].clone() for p in ps]
        for k in MODES:
            variations[k]=[tangent(a,h,opt.state[p]['exp_avg'],opt.state[p]['exp_avg_sq'],
                                   p.grad,decay[id(p)],t,rate,k,b)
                           for p,a,h,b in zip(ps,variations[k],action[k],v0,strict=True)]
        if t in (33,36,40,48):
            out={k:read(net,probe,[v[0] for v in path]) for k,path in variations.items()}
            result={'full_rms':float(out['full'].square().mean().sqrt())}
            for k in MODES[1:]:
                a,b=out['full'],out[k]
                result[k]=compare(a,b)
                result[k+'_specific']=compare(a-a.mean(0),b-b.mean(0))
            metrics[t-32]=result
            print(seed,arm,t-32,result['external'],result['fixed'],flush=True)
        del action,g,vectors
    return metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=(6501,6502,6503))
    args=p.parse_args()
    torch.set_num_threads(min(os.cpu_count() or 2,4))
    torch.use_deterministic_algorithms(True)
    err=check()
    print('analytic tangent check',err,flush=True)
    if not args.seed:
        return
    model.DEVICE='cpu'
    os.environ.setdefault('CIFAR_HOME','./data')
    CIFAR10(os.environ['CIFAR_HOME'],train=True,download=True)
    batch,_,_=model.data()
    with sdpa_kernel(SDPBackend.MATH):
        results={k:impulse(args.seed,k,batch) for k in ('WWW','PPP')}
    record=dict(seed=args.seed,check=err,results=results)
    Path(f'gate-{args.seed}.json').write_text(json.dumps(record,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
