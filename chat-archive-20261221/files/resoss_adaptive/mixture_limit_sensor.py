"""Optional control with sensor noise levels integrated into the candidate pool.

The extra candidate scales use a positive piecewise constant density r(s|Y).
The exact prior-to-r ratio is included at every candidate, including the
original one. No quantization of the physical simulator is performed.
"""
from common import np
import mixture_limit_block as blk
import mixture_limit as model
from period_core import quadrature
from scipy.special import softmax,expit
from functools import lru_cache
from numba import njit
LO=.018
HI=.16
@lru_cache(None)
def partition(count):
    edge=np.geomspace(LO,HI,count+1)
    width=np.diff(edge)
    mid=.5*(edge[:-1]+edge[1:])
    return edge,width,mid

@njit
def _logp(z,w,r,mid):
    n=len(z);Q=len(mid)
    out=np.empty((n,2,Q))
    for i in range(n):
        for l in range(2):
            u=(.5**2+.5*1.75+1.75**2)/3.*r[i,l]**2
            for h in range(Q):
                e=0.
                for j in range(len(w)):
                    a=mid[h]**2+.465*.1375*w[j]
                    b=a+w[j]*u
                    e+=np.log(a*b)+z[i,j,l]**2/a+z[i,j,2+l]**2/b
                out[i,l,h]=-.5*e
    return out

def bins(y,m,tau,count=48,guard=.02):
    if count<2 or guard<=0. or guard>1.:
        raise ValueError('A nonzero uniform mixture and at least two bins required.')
    z,w,d,b,r,R=model.frame(y,m,tau,instant=False)
    _,width,mid=partition(count)
    lp=_logp(z,w,r,mid)
    p=softmax(lp+np.log(width),axis=-1)
    return p*(1.-guard)+guard*width/(HI-LO)

def sample(sig,p,groups,rng):
    n=len(sig);count=p.shape[-1]
    edge,width,mid=partition(count)
    if np.min(sig)<LO or np.max(sig)>HI:raise ValueError('Sensor outside the original support.')
    u=rng.random((n,groups,2))
    j=(u[...,None]>p.cumsum(-1)[:,None,:,:]).sum(-1).clip(max=count-1)
    j[:,0]=np.searchsorted(edge,sig,side='right').clip(1,count)-1
    density=p[np.arange(n)[:,None,None],np.arange(2)[None,None,:],j]/width[j]
    x=edge[j]+rng.random(j.shape)*width[j]
    x[:,0]=sig
    return x,-np.log(density*(HI-LO)).sum(-1)

def proposal(data,y,m,theta,seed,tau,pool=16,beta=None,details=False,guard=.02):
    n,K=y.shape[:2]
    if pool<2 or pool%2:raise ValueError('Use an even pool size of at least two.')
    sig=data[6]
    if not (n>0 and K>=2 and np.all(sig>0) and tau>0. and m in (1,2,3)):
        raise ValueError('Invalid physical inputs.')
    x0=(data[0]-1j*data[1])/np.sqrt(2.)
    if np.min(abs(x0)**2)<.45-1.e-11 or np.max(abs(x0)**2)>1.85+1.e-11:
        raise ValueError('Need the original annular initial prior.')
    t=np.asarray(np.broadcast_to(theta,(n,)),dtype=float).copy()
    rng=np.random.default_rng(seed)
    eps=tau/K
    x=model.position(y)
    geom=blk.geometry(x,m)
    a,nodes=blk.pool_data(data,m,pool,rng,True)
    p=bins(y,m,tau,guard=guard)
    sigs,correction=sample(sig,p,pool//2,rng)
    sigs=np.concatenate([sigs,sigs],axis=1)
    correction=np.concatenate([correction,correction],axis=1)
    diag,sub=blk.moments(geom,nodes,np.zeros_like(sig),eps,m)
    variance=np.repeat(sigs*sigs,2,axis=2)
    idx4=np.arange(4)
    diag[:,:,idx4,idx4]+=2.*variance
    sub[:,:,idx4,idx4]-=variance
    tendency,dir0=blk.drift(x,a,m,t,eps)
    vals,_=blk.chain(diag,sub,np.diff(y,axis=1),tendency,dir0)
    weights=softmax(vals[:,:,0]+correction,axis=1)
    post_mean=(vals[:,:,1]*weights).sum(1)
    true=vals[:,0,1]
    idx=(rng.random((n,1))>weights.cumsum(1)).sum(1).clip(max=pool-1)
    select=lambda u:u[np.arange(n),idx]
    selected=select(a);sigp=select(sigs)
    cand=select(vals)[:,1]
    xi=rng.standard_normal(data[7].shape)
    clk=rng.standard_normal(data[8].shape)
    both=selected[:,6]>.5
    clk[both,:,1]=clk[both,:,0]
    eta=rng.standard_normal(y.shape)+1j*rng.standard_normal(y.shape)
    z0=rng.standard_normal(x.shape)+1j*rng.standard_normal(x.shape)
    xp,xi,clk,signal=blk.correct(y,m,tau,sigp,selected,xi,clk,eta,z0,geom,select(tendency),
                    select(diag)[:,None,:,:],select(sub)[:,None,:,:])
    inside=((abs(xp)**2>=.45)&(abs(xp)**2<=1.85)).all(1)
    yp=blk._forward(xp,selected,xi,clk,m,tau,t,quadrature(m))
    old=blk.path(data[7],data[8],geom,a[:,0,:],tendency[:,0,:],m,eps)
    def energy(v,scale):
        return np.sum(abs(v/scale[:,None,:])**2,axis=(1,2))
    log_current=.5*(energy(y-old-x0[:,None,:],sig)-(data[9]**2).sum((1,2,3)))
    log_proposed=.5*(energy(y-signal-xp[:,None,:],sigp)-energy(y-yp,sigp))
    ratio=log_proposed-log_current
    accept=inside*np.exp(np.minimum(0.,ratio))
    r=inside*expit(ratio)
    if beta is None:
        # Must be exchangeable under swapping the old and proposed scale.
        shat=p@partition(p.shape[-1])[2]
        c=abs(x)*np.array([[1.,m]])**2/shat
        beta=1./(1.+np.sqrt(K)*tau*np.linalg.norm(c,axis=1))
    elif np.ndim(beta)!=0 or not 0.<=beta<=1.:
        raise ValueError('Only a deterministic scalar beta in [0,1] is accepted.')
    naive=post_mean-true
    barker=r*(cand-true)
    extra=barker+(post_mean-cand)
    delta=barker+beta*extra
    if not np.isfinite(delta).all():raise ArithmeticError('Nonfinite MH correction.')
    out=dict(delta=delta,naive_delta=naive,accept=accept,outside=~inside,move=idx!=0,
          proposed=cand,frozen=true,pool_mean=post_mean,barker=barker,extra=extra,
          frozen_null=true+t*vals[:,0,2],frozen_curvature=vals[:,0,2],
          overlap=r,beta=np.broadcast_to(beta,(n,)),
          ess=1./np.sum(weights**2,axis=1),shared_prob=np.sum(nodes[:,:,3]*weights,axis=1))
    if details:out.update(idx=idx,candidates=a,nodes=nodes,weights=weights,values=vals,
        current_log_ratio=log_current,proposed_log_ratio=log_proposed,x=x,xp=xp,
        proposed_xi=xi,proposed_clock=clk,yp=yp,projected_current=old,projected_proposed=signal,
        scales=sigs,prior_adjustment=correction,bins=p)
    return out

def labels(data,m,theta,seed,tau=.72,pool=16,beta=None,guard=.02):
    """Use genuinely random priors including sigma. Require independent seed.
    The corrected score has the right conditional mean given only theta,Y.
    """
    import origin_project as op
    y,base=op.labels(data,m,theta,tau)
    out=proposal(data,y,m,theta,seed,tau,pool,beta,guard=guard)
    out.update(origin=base['origin'],mh=base['origin']+out['delta'],
               naive=base['origin']+out['naive_delta'])
    return y,out
