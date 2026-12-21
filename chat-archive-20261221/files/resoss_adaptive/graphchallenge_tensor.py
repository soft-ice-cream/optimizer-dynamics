"""Compact mixture sufficient statistics for observation-only graph inference.
For a graph with n nodes, the output of factors has shape [b,n,2,H,n,n].
The channel order is radial, angular and H=7 for the default calibration.
The local log potential for node i at bit vector a is
sum_channel logsumexp_h x.T @ F[b,i,channel,h] @ x,
where x = [1,atten*a] and a excludes the diagonal edge. Constant offsets
independent of the assignment are removed. Multiplying a by an additional
scalar or a directional gate does not require another tridiagonal solve.
"""
from graphchallenge_mixture import *
from graphchallenge_fast import fastbp
from math import exp,log

def factors(y,cal,*,ito=None,damp=None,mid=None,phase=None,sensor=None):
    """Returns the unscaled per-component quadratics. Use the calibrated
    attenuation only when evaluating. This avoids applying it twice.
    """
    overrides=dict(ito=ito,damp=damp,mid=mid,phase=phase,sensor=sensor)
    cfg={k:(cal['cfg'][k] if v is None else v)for k,v in overrides.items()}
    b,n=y.shape[:2]
    if not 2<=n<=11:raise ValueError('Current observation helper supports 2 to 11 nodes')
    A,noise,_=geom(y,mid=cfg['mid'],phase=cfg['phase'],sensor=cfg['sensor'])
    r=A[:,2];k=r.shape[-1]
    dr=A[:,[0,2,3,*range(4,n+3)]]
    da=A[:,[1,2,*range(n+3,2*n+2)]]
    dmean=cal['heat']
    priors=len(cal['r_grid'])
    if len(cal['a_grid'])!=priors:raise ValueError('Use equal channel sizes')
    out=np.empty((b*n,2,priors,n,n))
    for j,D in enumerate(cal['r_grid']):
        V,L=stats(dr,np.full_like(r,D),noise,0.)
        shift=cal['gamma']*(1.+cfg['damp']*(D/dmean-1.))
        q=np.array([1.,shift,-.5*D*cfg['ito']])
        Q=out[:,0,j]
        Q[:,0,0]=np.log(cal['r_mix'][j])-.5*(L+np.einsum('bij,i,j->b',V[:,:3,:3],q,q))
        Q[:,0,1:]=.5*(V[:,3:,:3]@q)
        Q[:,1:,0]=Q[:,0,1:]
        Q[:,1:,1:]=-.5*V[:,3:,3:]
    for j,v in enumerate(cal['a_grid']):
        V,L=stats(da,v*r**2+dmean,noise,cal['dtune'])
        Q=out[:,1,j]
        Q[:,0,0]=np.log(cal['a_mix'][j])-.5*(L+V[:,0,0])
        Q[:,0,1:]=.5*V[:,0,2:]
        Q[:,1:,0]=Q[:,0,1:]
        Q[:,1:,1:]=-.5*V[:,2:,2:]
    out[:,:,:,0,0]-=logsumexp(out[:,:,:,0,0],axis=2,keepdims=True)
    if not np.isfinite(out).all():raise ArithmeticError('Bad mixture factors')
    return out.reshape(b,n,2,priors,n,n)

@njit
def _enumerate(F,weight):
    b,n,s,h,_,_=F.shape
    L=1<<(n-1)
    E=np.zeros((b,n,L))
    score=np.empty((h,L))
    diff=np.empty(L)
    for u in range(b):
        for i in range(n):
            for p in range(s):
                z=weight[u,i,p]
                for j in range(h):
                    q=F[u,i,p,j]
                    score[j,0]=q[0,0]
                    for a in range(1,n):
                        diff[0]=z*(2.*q[a,0]+z*q[a,a])
                        width=1
                        for prev in range(1,a):
                            delta=2.*z*z*q[a,prev]
                            for t in range(width):diff[width+t]=diff[t]+delta
                            width*=2
                        for t in range(width):score[j,width+t]=score[j,t]+diff[t]
                for t in range(L):
                    peak=score[0,t]
                    for j in range(1,h):peak=max(peak,score[j,t])
                    total=0.
                    for j in range(h):total+=exp(score[j,t]-peak)
                    E[u,i,t]+=log(total)+peak
    return E
def evaluate(F,atten=1.):
    """Evaluate all assignments. Attenuation broadcasts to [b,n,2]."""
    if F.ndim!=6 or F.shape[-2:]!=(F.shape[1],F.shape[1]) or not 2<=F.shape[1]<=11:
        raise ValueError('Explicit assignment enumeration expects 2<=n<=11')
    g=np.array(np.broadcast_to(atten,F.shape[:3]),dtype=float)
    return _enumerate(F,g)
def infer(y,cal,atten=None):
    f=factors(y,cal)
    if atten is None:atten=cal['cfg']['atten']
    E=evaluate(f,atten)
    return fastbp(E,y.shape[1])
def verify():
    rows=[]
    for i in (0,1,2,3,4):
        tr,y,lab=observations(i,start=1882300000,ntr=256,ntest=256)
        cfg=calibration(tr)
        t=time.perf_counter()
        F=factors(y,cfg)
        build=time.perf_counter()-t
        for a in (0.,.94,1.,1.05):
            t=time.perf_counter()
            E=evaluate(F,a)
            proposed=fastbp(E,y.shape[1])
            fast=time.perf_counter()-t
            t=time.perf_counter()
            ref=potential(y,cfg,atten=a)
            original=bp(ref,y.shape[1])
            slow=time.perf_counter()-t
            d=abs(ref-E).max();e=abs(original-proposed).max()
            assert max(d,e)<1.e-9
            rows.append(dict(i=i,n=len(y),gain=a,max_E=d,max_logit=e,build=build,eval_s=fast,slow_s=slow))
        print(rows[-1],flush=True)
    save('graphchallenge_tensorcheck',rows)
if __name__=='__main__':verify()
