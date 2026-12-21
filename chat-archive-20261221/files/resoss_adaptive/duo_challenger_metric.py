"""Evaluate sign probabilities and both means of bounded autoregressive NPEs."""
from common import *
import duo_challenger_base as base
import duo_challenger_flow as flow
import duo_challenger_linear as lin
import duo_net as joint
from duo_plan import AMP, read_data, seed
from scipy.special import softmax
from functools import lru_cache
@lru_cache(None)
def integrated(n):
    """Integral from -1 to each node of the Legendre interpolating polynomial."""
    x,w=base.nodes(n)
    z=np.polynomial.legendre.legvander(x,n)
    ant=np.column_stack([1.+x,z[:,2:]-z[:,:-2]])
    out=(.5*ant)@(z[:,:-1].T*w)
    assert np.max(abs(out.sum(1)-.5*(1.+x)))<1.e-10
    return out
def residual_block(y,c,n):
    b,e,h,r,g,l=base.coeff(y)
    x,w=base.nodes(n)
    xx=np.broadcast_to(x,(len(b),n))
    lden,v=base.logparts((b,e,h,r,g,l),xx,xx)
    D=np.exp(lden-base.logsumexp(lden+np.log(w),axis=1)[:,None])
    U=np.clip(D@integrated(n).T,0.,1.)
    # Residual flow has exactly one bin and no interior knot.
    f1,F1=flow.transform(c[:,None,0],U,1)
    grid=flow.condition(c,U)
    _,F2=flow.transform(grid,v,1)
    weight=D*np.exp(f1)*w[None,:]
    mass=weight.sum(1)
    src=weight/mass[:,None]
    mean1=src@x
    prob=(src*(1.-F2)).sum(1)
    # E[T2|T1] = 1 - integral_{-1}^1 F2(t2|t1)dt2.
    lo=np.full((len(b),n),-np.inf)
    top=np.full((len(b),n,n),-np.inf)
    for i in (0,1):
        coef=e[:,i,None]-r[:,i,None]*x
        curv=g[:,i,None]
        prior=l[:,i,None]+x*(b[:,i,None]-.5*h[:,i,None]*x)
        d=base.zint(coef,curv)
        z=base.zint(coef[...,None],curv[...,None],x)
        lo=np.logaddexp(lo,prior+d)
        top=np.logaddexp(top,prior[:,:,None]+z)
    V=np.clip(np.exp(top-lo[:,:,None]),0.,1.)
    _,G=flow.transform(grid[:,:,None,:],V,1)
    mean2=((1.-2.*(G@w))*src).sum(1)
    return np.column_stack([AMP*mean1,AMP*mean2,prob,mass])
def residual(y,c,n=24):
    out=np.empty((len(c),4))
    for k,ii in base.groups(y,n):
        if k>=512:
            # At most a handful of very sharp trajectories. Split to cap memory.
            block=1
        else:block=max(1,min(256,300000//(k*k)))
        for start in range(0,len(ii),block):
            ix=ii[start:start+block]
            out[ix]=residual_block(base.pick(y,ix),c[ix],k)
    return out
def bin_nodes(c,k,n):
    z,w=base.nodes(n)
    if k==1:width=np.ones((*c.shape[:-1],1))
    else:
        width=flow.FLOOR+(1.-k*flow.FLOOR)*softmax(c[...,:k],axis=-1)
    left=width.cumsum(-1)-width
    at=left[...,None]+.5*width[...,None]*(1.+z)
    weight=width[...,None]*w
    return at.reshape((*c.shape[:-1],k*n)),weight.reshape((*c.shape[:-1],k*n))
def direct_block(c,k,n):
    u,w=bin_nodes(c[:,0],k,n)
    d,F=flow.transform(c[:,0,None,:],u,k)
    weight=w*np.exp(d)
    mass=weight.sum(1)
    denom=weight/mass[:,None]
    a=flow.condition(c,u)
    _,cut=flow.transform(a,u,k)
    prob=((1.-cut)*denom).sum(1)
    m1=(denom*(2.*u-1.)).sum(1)
    v,r=bin_nodes(a,k,max(6,n//2))
    _,G=flow.transform(a[:,:,None,:],v,k)
    m2=((1.-2.*(G*r).sum(-1))*denom).sum(1)
    return np.column_stack([AMP*m1,AMP*m2,prob,mass])
def direct(c,k,n=12):
    return np.concatenate([direct_block(c[i:i+64],k,n) for i in range(0,len(c),64)])
def flow_score(x,cfg,high=False):
    c=flow.output(x['y'],cfg)
    gain,pit=flow.evaluate(x,cfg)
    if int(cfg['residual']):
        assert int(cfg['k'])==1
        val=residual(x['y'],c,48 if high else 24)
    else:
        val=direct(c,int(cfg['k']),40 if high else 16)
    return np.column_stack([gain,val,pit])
def linear_score(x,cfgs,high=False):
    y=x['y'];n=len(x['theta'])
    out={k:np.empty((n,4))for k in cfgs}
    corr={k:lin.output(y,p)if p is not None else np.zeros((n,5))for k,p in cfgs.items()}
    for k,sel in base.groups(y,40 if high else 20):
        block=max(1,min(512,500000//(k*k)))
        for j in range(0,len(sel),block):
            ix=sel[j:j+block]
            obs=base.pick(y,ix)
            cache=joint.evaluation(obs,x['theta'][ix],nodes=k)
            for name,arr in corr.items():
                z=arr[ix]
                a=cache['lp']+cache['logw']+z@cache['P'].T
                logZ=base.logsumexp(a,axis=-1)
                weights=np.exp(a-logZ[:,None])
                gain=cache['hard']+(z*cache['measure']).sum(1)-logZ
                prob=weights[:,:k*k].sum(1)
                out[name][ix]=np.column_stack([gain,AMP*(weights@cache['t']),prob])
    return out
def check():
    import torch
    torch.set_num_threads(1)
    rows=[]
    for m in (1,2,3):
        tr=flow.data(read_data(m,0,True,True))
        te=flow.data(read_data(m,0,False,True))
        sel=np.r_[np.arange(128),np.argsort(te['y']['h'].max((1,2,3)))[-32:]]
        d={k:(base.pick(v,sel)if k=='y'else v[sel])for k,v in te.items()}
        for k,method in [(3,False),(1,True)]:
            cfg=flow.fit(tr,seed(m,0,True)+7000,k=k,residual=method,steps=128)
            low=flow_score(d,cfg)
            high=flow_score(d,cfg,True)
            c=flow.output(d['y'],cfg)
            inv={a:(-b if a in ('odd','s')else b) for a,b in d['y'].items()}
            neg=flow.output(inv,cfg)
            u=d['u'] if method else .5*(1.+d['theta']/AMP)
            f,g=flow.loglik(neg,1.-u,k)
            a,b=flow.loglik(c,u,k)
            err=abs(low-high).max(0)
            if method:
                # When knot outputs vanish, a residual flow must equal the analytical base.
                raw=residual(d['y'],0.*c)
                ret=linear_score(d,{'base':None})['base']
                nom=max(abs(raw[:,:3]-ret[:,1:4]).max(),abs(d['base']-ret[:,0]).max())
            else:nom=0.
            diag=dict(m=m,mode='residual'if method else 'direct',mx=err[1],my=err[2],prob=err[3],
                      mirror=max(abs(f-a).max(),abs(g+b-1.).max()),mass=max(abs(low[:,4]-1.)),base=nom)
            print(diag,flush=True)
            rows.append(diag)
    save('duo_challenger_metric',rows)
if __name__=='__main__':check()
