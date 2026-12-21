"""Null-only score calibration by local response and information identities.
Fit receives no coupled observations and no labels. Its simulation comparator,
if requested in diagnostics, lives in a separate script.
"""
from graphchallenge_tensor import *
import replay_conditional as rc

def differentiate(F):
    """First and negative second derivatives of a paired log potential at 0."""
    if F.shape[1]!=2:raise ValueError("Requires two-node independent records")
    p=softmax(F[...,0,0],axis=-1)
    slope=2.*F[...,0,1]
    s=(slope*p).sum(-1)
    h=(-2.*F[...,1,1]*p).sum(-1)-(p*(slope-s[...,None])**2).sum(-1)
    return s.sum(1),h.sum(1)

def summaries(y,cal):
    return differentiate(factors(y,cal))

def adjusted_clock(y,cal,seed,*,sample=True):
    """Measured increments, node-specific empirical posterior and independent random numbers."""
    n,N,K=y.shape[:3]
    g=observations_geom(y)
    delta=g['da'].reshape(-1,K-1)
    r=g['r'].reshape(-1,K-1)
    noise=np.sqrt(g['noise']).reshape(-1,1)/g['radius'].reshape(-1,K)
    if N==2:F=factors(y,cal)
    else:
        yy=y.reshape(-1,2,K,P)
        F=factors(yy,cal)
    w=softmax(F[...,0,0],axis=-1).reshape(len(r),2,-1)
    gen=np.random.default_rng(seed)
    if sample:
        j=np.sum(gen.uniform(size=(len(r),2,1))>np.cumsum(w,axis=-1),axis=-1)
        j=np.minimum(j,w.shape[-1]-1)
        heat=cal['r_grid'][j[:,0],None]
        speed=cal['a_grid'][j[:,1],None]
    else:
        heat=(w[:,0]@cal['r_grid'])[:,None]
        speed=(w[:,1]@cal['a_grid'])[:,None]
    base=np.sqrt(heat)/r
    drift=cal['dtune']
    diag=(speed+base**2)*(2./3.)+noise[:,:-1]**2+noise[:,1:]**2
    sub=(speed+base[:,:-1]*base[:,1:])/6.-noise[:,1:-1]**2
    if sample:
        c=np.sqrt(speed)*rc.moving(gen,delta.shape)+np.sqrt(drift)*gen.standard_normal(speed.shape)
        obs=c+base*rc.moving(gen,delta.shape)+np.diff(noise*gen.standard_normal(noise.shape),axis=-1)
    else:c=obs=np.zeros_like(delta)
    rhs=np.stack([delta-obs,np.ones_like(delta)],axis=-1)
    h=rc.solve(diag,sub,rhs)
    mu=drift*h[:,:,0].sum(1,keepdims=True)/(1.+drift*h[:,:,1].sum(1,keepdims=True))
    off=h[:,:,0]-mu*h[:,:,1]
    t=off*(2./3.)
    t[:,1:]+=off[:,:-1]/6.
    t[:,:-1]+=off[:,1:]/6.
    return (c+speed*t+mu).reshape(n,N,K-1)
def observed_shifts(y,cal,seed,mode):
    if mode=='phase':return replay.shifts(y,DT,'phase')
    if mode=='nominal':return rc.clock(y,DT,seed)
    if mode=='post':return adjusted_clock(y,cal,seed)
    if mode=='mean':return adjusted_clock(y,cal,seed,sample=False)
    if mode=='prior':return rc.clock(y,DT,seed,prior=True)
    if mode=='constant':return replay.shifts(y,DT,'constant')
    raise KeyError(mode)
def perturb(y,cal,seed,mode='post',h=DT):
    """A single edge with infinitesimal strength. Both signs share the clock."""
    w=observed_shifts(y,cal,seed,mode)
    A=np.broadcast_to(np.array([[0.,1.],[1.,0.]]),(len(y),2,2))
    gamma=cal['gamma']/DT
    return tuple(replay.replay(y,A,DT,d*h,'known',clock=w,gamma=gamma,wave=True) for d in (1.,-1.))
def responsiveness(y,cal,seed,mode='post',h=DT):
    plus,minus=perturb(y,cal,seed,mode,h)
    return (summaries(plus,cal)[0]-summaries(minus,cal)[0])/(2.*h)
def estimates(s,h,c):
    if s.shape!=h.shape or s.shape!=c.shape or s.shape[1]!=2:
        raise ValueError('Two-channel pairwise sample expected')
    H=h.mean(0)
    C=c.mean(0)
    U=s.T@s/len(s)
    total=H.sum()/U.sum()
    atten=C.sum()/H.sum()
    alpha=C/H
    beta=np.linalg.solve(U,C)/alpha
    if min(H.min(),C.min(),total,atten,alpha.min(),beta.min())<=0.:
        raise ArithmeticError('Invalid response. More null observations may be needed.')
    return dict(U=U,H=H,C=C,pair_temperature=total,pair_gain=atten,temperature=beta,gain=alpha)
def calibrate(train,seed,mode='post',h=DT):
    if train.ndim!=4 or train.shape[0]*train.shape[1]%2!=0:raise ValueError('Need an even number of singleton records')
    y=np.ascontiguousarray(train).reshape(-1,2,*train.shape[-2:])
    cal=calibration(train)
    s,H=summaries(y,cal)
    c=responsiveness(y,cal,seed,mode,h)
    return cal,estimates(s,H,c)
def channels(F,scale):
    """Return per-channel log-potential tables, with p=0 normalized."""
    val=np.broadcast_to(np.asarray(scale),F.shape[:3])
    z=[]
    for k in range(2):
        a=evaluate(F[:,:,k:k+1],val[:,:,k:k+1])
        z.append(a-a[:,:,:1])
    return np.stack(z,-1)
def apply_calibration(F,fit,kind='channel'):
    n=F.shape[1]
    if kind=='empirical':E=evaluate(F)
    elif kind=='scaled':E=evaluate(F,.94)
    elif kind=='bartlett':E=evaluate(F)*fit['pair_temperature']
    elif kind=='pair':E=evaluate(F,fit['pair_gain'])*fit['pair_temperature']
    elif kind=='channel':E=channels(F,fit['gain'])@fit['temperature']
    else:raise ValueError(kind)
    return fastbp(E,n)
def infer_response(y,cal,fit,kind='channel'):
    return apply_calibration(factors(y,cal),fit,kind)
