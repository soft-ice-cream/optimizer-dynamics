"""Real nonlinear continuation vs the exact tangent prediction. Only training split is loaded."""
import os,sys,csv,time
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
torch.set_num_threads(1)
if hasattr(torch.backends.cuda.matmul,'fp32_precision'):torch.backends.cuda.matmul.fp32_precision='ieee'
else:torch.set_float32_matmul_precision('highest')
P=Path(__file__).resolve().parent/'out'
DEV='cuda' if torch.cuda.is_available() else 'cpu'
B=16;L=16;N=128;beta=.9
NAMES=('uniform','norm','oneFull','winFull','phaseFull','finite','phase')
def ten(x,dtype=torch.float32):return torch.as_tensor(x,dtype=dtype,device=DEV)
def loss(task,z,y):
    if task==0:return -(F.log_softmax(z,-1)*y).sum(-1).mean(1)
    if task==1:return (F.softplus(z)-y*z).mean((1,2))
    return .5*(z-y).square().mean((1,2))
def fwd(x,U,V):
    h=torch.tanh(x@U)
    return h,h@V[:,:-1]+V[:,None,-1,:]
def grad(task,x,y,U,V,h,z,w):
    pp=z.softmax(-1)if task==0 else z.sigmoid()if task==1 else z
    d=(pp-y)*w/(x.shape[1])
    a=x.transpose(1,2)@((d@V[:,:-1].transpose(1,2))*(1.-h.square()))
    b=torch.cat((h.transpose(1,2)@d,d.sum(1,keepdim=True)),dim=1)
    return a,b
def rollout(task,eta,x,y,params,idx=None,weights=None,debug=False):
    U0,V0,g0,f0=params
    h0,z0=fwd(x,U0,V0)
    X=x if idx is None else x[0,idx]
    Y=y if idx is None else y[0,idx]
    h,z=fwd(X,U0,V0)
    g,f=grad(task,X,Y,U0,V0,h,z,1. if idx is None else weights)
    if debug:
        u=U0.repeat(len(X),1,1).requires_grad_()
        v=V0.repeat(len(X),1,1).requires_grad_()
        z=fwd(X,u,v)[1]
        l=loss(task,z,Y).sum()
        gu,gv=torch.autograd.grad(l,(u,v))
        assert max(float((gu-g).abs().max()),float((gv-f).abs().max()))<1e-5
    U=U0;V=V0;vu=g0;vv=f0
    losses=[];drifts=[]
    for t in range(1,L+1):
        vu=beta*vu-eta*g
        vv=beta*vv-eta*f
        U=U+vu;V=V+vv
        h,z=fwd(x,U,V)
        losses.append(loss(task,z,y))
        if t in (1,4,16):
            approx=(x@(U-U0)*(1.-h0*h0))@V0[:,:-1]+h0@(V-V0)[:,:-1]+(V-V0)[:,None,-1,:]
            diff=z-z0
            if task==0: # remove logit shifts invisible to softmax
                approx=approx-approx.mean(-1,keepdim=True)
                diff=diff-diff.mean(-1,keepdim=True)
            drifts.append(torch.stack(((approx-diff).square().sum((1,2)),diff.square().sum((1,2))),1))
        if t<L:g,f=grad(task,x,y,U,V,h,z,1.)
    return torch.stack(losses).cpu().numpy().astype(float),torch.stack(drifts).cpu().numpy().astype(float)
def linear(C,lam,vel,eta,idx=None,weights=None):
    g=C.mean(0)
    kick=g[None]if idx is None else (C[idx]*weights).mean(1)
    dx=0.;v=vel[None];values=[]
    for t in range(L):
        v=beta*v-eta*(kick if t==0 else g+lam*dx)
        dx=dx+v
        values.append((dx*(g+.5*lam*dx)).sum(1))
    return np.array(values)
def main():
    with (P/'spectrum.csv').open(encoding='utf8')as f:info=list(csv.DictReader(f))
    start=time.perf_counter()
    for j,s in enumerate(info):
        task,r,t=map(int,(s['task'],s['r'],s['t']))
        key=f'{task}_{r}_{t}.npz'
        with np.load(P/('s_'+key))as z:
            params=[ten(z[q])[None]for q in ('U','V','vU','vV')]
            eta=float(z['eta'])
        with np.load(P/('probe_'+key))as z:
            x,y=ten(z['x'])[None],ten(z['y'])[None];n=x.shape[1]
            C,lam,vel=[z[q]for q in ('C','lam','vel')]
            base,det_drift=rollout(task,eta,x,y,params,debug=t==0 and r==0)
            ref=linear(C,lam,vel,eta)
            unif=np.random.default_rng(185000000+task*100000+r*1000+t).random((N,B))
            results=dict(base=base,ref=ref,drift=det_drift)
            for name in NAMES:
                probs=z[name]
                c=probs.cumsum();c[-1]=1.
                idx=np.searchsorted(c,unif)
                weights=1./(n*probs[idx,None])
                a,drift=rollout(task,eta,x,y,params,ten(idx,torch.long),ten(weights))
                q=linear(C,lam,vel,eta,idx,weights)
                assert a.shape==q.shape==(L,N)and np.isfinite(a).all()and np.isfinite(q).all()
                results[name]=a-base
                results['tan_'+name]=q-ref
                results['drift_'+name]=drift
            np.savez(P/('outcome_'+key),**results)
        if (j+1)%6==0:print(j+1,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()
