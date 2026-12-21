"""Exchangeable proposals coupled to an exact retained endpoint.

The common Gaussian center is a nuisance on an extended state space.
Its conditional law is obtained using the *proposal* CDF of the exact
anchor. Thus the same p/q importance weights remain valid for correlated
proposal clouds. No anchor-conditioned importance weight is substituted.
"""
from common import np
from math import log
from scipy.special import ndtr,ndtri,ndtri_exp,log_ndtr,softmax,logsumexp
from period_core import njit,quadrature
from ends_geo_pf_static import LOW,HIGH
from ends_geo_pf_smooth import chart,flow,dual,tangent,paired,anchor,FULL
import ends_geo_pf_smooth as sm

@njit
def _recover(R,ex,ec,u,X,C):
    for a in range(len(X)):
        for k in range(X.shape[1]):
            tangent._assemble(R[a,k],ex[a,k],ec[a,k],u[a,k],X[a,k],C[a,k])

def _gaussian(p):
    flip=p[...,1]<p[...,0]
    return np.where(flip,-1.,1.)*ndtri_exp(np.where(flip,p[...,1],p[...,0]))

def _uniform(z):
    return np.stack([log_ndtr(z),log_ndtr(-z)],axis=-1)

def _invstatic(h,hist,rng):
    n=len(h);bins=hist.shape[-1]
    x=(h-LOW)/(HIGH-LOW)
    x[:,6]=(h[:,6]+rng.random(n))*.5
    z=np.log(h[:,7:]/LOW[7:])/np.log(HIGH[7:]/LOW[7:])*bins
    ix=np.floor(z).astype(int).clip(0,bins-1)
    sums=np.concatenate([np.zeros((n,2,1)),np.cumsum(hist,axis=2)],axis=2)
    get=lambda a:np.take_along_axis(a,ix[:,:,None],axis=2)[:,:,0]
    x[:,7:]=get(sums)+get(hist)*(z-ix)
    if not np.all((x>0.)&(x<1.)):raise ArithmeticError('Static inverse out of support.')
    return ndtri(x)

def _forward(z,hist):
    n=len(z);bins=hist.shape[-1]
    x=ndtr(z)
    out=LOW+(HIGH-LOW)*x
    out[:,6]=x[:,6]>.5
    sums=np.concatenate([np.zeros((n,2,1)),np.cumsum(hist,axis=2)],axis=2)
    ix=(sums<x[:,7:,None]).sum(2).clip(1,bins)-1
    get=lambda a:np.take_along_axis(a,ix[:,:,None],axis=2)[:,:,0]
    y=((x[:,7:]-get(sums))/get(hist)+ix)/bins
    out[:,7:]=LOW[7:]*np.exp(np.log(HIGH[7:]/LOW[7:])*y)
    if not np.all((x>0.)&(x<1.)):raise ArithmeticError('Static proposal tail exceeded precision.')
    return out

def _center(z,rho,rng):
    return np.sqrt(rho)*z+np.sqrt(1.-rho)*rng.standard_normal(z.shape)

def _children(z,ids,rho,rng):
    return np.sqrt(rho)*z[ids]+np.sqrt(1.-rho)*rng.standard_normal((len(ids),*z.shape[1:]))

def _tilted(state,owner,h0,rho,rng,pool,truth=None):
    n=len(owner)
    own=np.repeat(owner,pool)
    hist=state['hist'][own]
    v=_children(h0,own,rho,rng)
    h=_forward(v,hist)
    if truth is not None:h[::pool]=truth
    p=state['p']
    z=dual._both_evidence(own,h,p['obs'],p['r'],*state['G'],state['eps'])
    score=logsumexp(z,axis=1)-log(2.)+chart._prior_over_proposal(hist,h[:,7:])
    scores=score.reshape(n,pool)
    Z=logsumexp(scores,axis=1)-log(pool)
    if truth is not None:return truth,Z
    cdf=softmax(scores,axis=1).cumsum(1)
    idx=(cdf<rng.random((n,1))).sum(1).clip(0,pool-1)
    return h[np.arange(n)*pool+idx],Z

def _evaluate(state,owner,h,side,X,C,rng,*,truth=None,noise=None,sweeps=2,local=True,
              ridge=1.e-7,schedule=FULL,knots=9,temperature=1.,static_floor=1.e-4):
    p=state['p'];m=state['m'];eps=state['eps'];coef=quadrature(m)
    n=len(h);retained=np.full(n,truth is not None,bool)
    tr=dict(schedule=schedule,knots=knots,temperature=temperature,floor=static_floor)
    s,jac=paired(state,h,owner,side,**tr)
    shared=s[:,0,6]>.5
    if not np.array_equal(s[:,0,6],s[:,1,6]):
        raise ValueError('This continuous transport cannot change the clock dimension.')
    if truth is None:C[shared,:,1]=C[shared,:,0]
    h0=s[:,0].copy()
    z0=dual._both_evidence(owner,h0,p['obs'],p['r'],*state['G'],eps)
    b=flow._backends(np.repeat(owner,2),s.reshape(-1,9),p['obs'],p['r'],
                     *state['G'],eps,np.tile([1.,-1.],n))
    z,ex,ec,R=sm._project(owner,s.mean(1),state['G'][0],state['U'],X,C)
    guide=sm._pilot(owner,s,m,eps,p['obs'],p['phase'],p['r'],coef,ex,ec,R,b[2],b[3],sweeps,ridge)
    mu,V=guide[:2]
    phase=p['phase'][owner,0]
    x=np.empty((n*2,4));wt=np.empty(n*2)
    ix=2*np.arange(n)+side;jx=2*np.arange(n)+1-side
    x[ix],wt[ix],noise=sm._initial(mu[ix,0],V[ix,0],phase,rng,truth=truth,noise=noise)
    x[jx],wt[jx],_=sm._initial(mu[jx,0],V[jx,0],phase,rng,noise=noise)
    a,_,_,u=sm._walk(owner,s,m,eps,p['obs'],p['phase'],p['r'],coef,z,ex,ec,R,b[2],
                     *guide,x,wt,side,retained,local,False)
    a[:,1]+=jac
    base=logsumexp(a,axis=1)-logsumexp(z0,axis=1)
    r=np.tanh(.5*(a[:,0]-a[:,1]))
    reference=None
    if truth is not None:
        X0=np.empty_like(X);C0=np.empty_like(C)
        _recover(R,ex,ec,u,X0,C0)
        # Add one independent auxiliary lane under the shared-clock prior
        # so every h has a common-dimensional Gaussian reference.
        C0[shared,:,1]=rng.standard_normal((shared.sum(),*C0.shape[1:2],C0.shape[-1]))
        reference=(h0,_gaussian(noise),X0,C0)
    return base,r,reference

def particles(state,rng,*,truth,count=9,pool=8,static=.65,initial=.55,path=.55,**options):
    if count<1 or pool<1:raise ValueError('Positive counts required.')
    if any(np.min(x)<0. or np.max(x)>1. for x in (static,initial,path)):
        raise ValueError('Out-of-range coupling.')
    n=len(truth['s']);owner=np.arange(n)
    side=(truth['s']<0.).astype(int)
    w=np.empty((n,count));r=np.empty_like(w)
    a,r[:,0],ref=_evaluate(state,owner,truth['slots'],side,truth['xi'],truth['clk'],rng,
                           truth=truth['x'],**options)
    h0,u0,X0,C0=ref
    h=_center(_invstatic(h0,state['hist'],rng),static,rng)
    _,Z=_tilted(state,owner,h,static,rng,pool,h0)
    w[:,0]=a+Z
    if count>1:
        own=np.repeat(owner,count-1)
        slot,A=_tilted(state,own,h,static,rng,pool)
        u=_children(_center(u0,initial,rng),own,initial,rng)
        X=_children(_center(X0,path,rng),own,path,rng)
        C=_children(_center(C0,path,rng),own,path,rng)
        value,sign,_=_evaluate(state,own,slot,np.zeros(len(own),int),X,C,rng,
                               noise=_uniform(u),**options)
        w[:,1:]=(value+A).reshape(n,count-1)
        r[:,1:]=sign.reshape(n,count-1)
    p=softmax(w,axis=1)
    if not np.isfinite([r,p]).all():raise ArithmeticError('Nonfinite posterior.')
    return dict(raw=r[:,0],signs=r,weights=p,logw=w,label=(p*r).sum(1),
                neff=1./(p*p).sum(1),static_anchor=p[:,0])

def bank(data,m,tau,seed,*,chunk=24,bins=24,floor=.02,mode='prior',**options):
    if chunk<1:raise ValueError('Positive chunk size required.')
    rng=np.random.default_rng(seed)
    y,M,truth,old=anchor(data,m,tau,rng,mode)
    out=[]
    for start in range(0,len(M),chunk):
        sl=slice(start,start+chunk)
        state=chart.prepare(y[sl],m,tau,bins=bins,floor=floor)
        out.append(particles(state,rng,truth={k:v[sl]for k,v in truth.items()},**options))
    d={k:np.concatenate([row[k]for row in out])for k in out[0]}
    d.update(y=y,M=M,anchor_sign=truth['s'],old=old)
    return d

def labels(data,m,tau,seed,**options):
    b=bank(data,m,tau,seed,**options)
    return b['y'],b['M'],b['label']
