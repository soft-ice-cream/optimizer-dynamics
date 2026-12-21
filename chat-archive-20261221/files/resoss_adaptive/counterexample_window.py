"""Finite-window clock control from a frozen rotating-frame observation model.

This module accepts the same observation and teacher metadata as period_shift.smooth.
Given Y, static data and the pre-sampled shared-clock flag, the direction is fixed.
The working covariance chooses a control only. Score evaluation always uses the
full nonlinear simulator. No formal network checkpoints are used for fitting.
"""
from common import np
from functools import lru_cache
from period_shift import S,TAU,mask,clock_stats,smooth
from period_bounded import simulate,_local
import period_flow_kernel as flow

@lru_cache(None)
def template(m,mode='full'):
    if m not in (1,2,3):raise ValueError('frequency ratio')
    theta=2.*np.pi/S*np.arange(S)[:,None]*np.array([1,m])[None]
    car=np.stack([np.cos(theta),-np.sin(theta)],-1)
    # Unit deterministic momentum force and nominal leading thermal response.
    e=np.stack([np.sin(theta),np.cos(theta)],-1)/np.sqrt(2.)
    b=-2.*e
    # M_j multiplies a rotating-frame perturbation entering after sample j.
    # Odd microsteps are not sampled.
    B=np.zeros((S,4,4));M=np.zeros_like(B)
    for i in (0,1):
        sl=slice(2*i,2*i+2)
        c=car[:,i];r=b[:,i]
        B[:,sl,sl]=r[:,:,None]*r[:,None,:]
        W=c[:,:,None]*c[:,None,:]*(4./S)
        W[1::2]=0.
        M[:,sl,sl]=np.eye(2)[None]-W.cumsum(0)
    M[-2:]=0.
    if mode=='ramp':
        M=(1.-(np.arange(S)+.5)/S)[:,None,None]*np.eye(4)
    elif mode=='phase':
        M=(1.-(np.arange(S)//2+1.)*2./S)[:,None,None]*np.eye(4)
    elif mode!='full':
        raise ValueError('unknown observation template')
    # Tr[(I-M) C M^T], Tr[M C M^T] averaged over steps, C a 4x4 matrix.
    Z=np.einsum('sij,skl->jlik',M,M).reshape(16,16)/S
    # Exact average response of heat kicks. Heat D is scalar per mode and commutes.
    return car,e,M,M.mean(0),Z,(M@B).mean(0),(M@B@M.swapaxes(-2,-1)).mean(0)

def saturated(q):
    d=np.maximum(0.,abs(q)-4.)
    r=1./(1.+d**4)
    return np.sign(q)*(np.minimum(abs(q),4.)+d*r**.25),r**1.25

def solve(diag,lower,rhs,check=False):
    # Lower[k] has rows at k+1 and columns at k. Positive-definite Schur pivots.
    n,K=rhs.shape[:2]
    if diag.shape!=(n,K,4,4) or lower.shape!=(n,K-1,4,4) or rhs.shape!=(n,K,4):
        raise ValueError('block shapes')
    a=diag.copy();b=rhs[...,None].copy()
    upper=lower.swapaxes(-1,-2).copy()
    for j in range(K-1):
        pack=np.concatenate([upper[:,j],b[:,j]],axis=-1)
        u=np.linalg.solve(a[:,j],pack)
        upper[:,j]=u[:,:,:4]
        b[:,j]=u[:,:,4:]
        a[:,j+1]-=lower[:,j]@upper[:,j]
        b[:,j+1]-=lower[:,j]@b[:,j]
    b[:,-1]=np.linalg.solve(a[:,-1],b[:,-1])
    for j in range(K-2,-1,-1):
        b[:,j]-=upper[:,j]@b[:,j+1]
    if check:
        eps=diag@b
        eps[:,1:]+=lower@b[:,:-1]
        eps[:,:-1]+=lower.swapaxes(-2,-1)@b[:,1:]
        np.testing.assert_allclose(eps[...,0],rhs,rtol=1.e-8,atol=1.e-9)
    return b[...,0]

def states(data,y,tau,anchor=True):
    z=smooth(data,y,tau)
    if anchor:
        # The initial state is a known teacher covariate. A deterministic
        # taper avoids replacing it by a pure sensor average as tau -> 0.
        eps=tau/y.shape[1]
        x0=(data[0]-1j*data[1])/np.sqrt(2.)
        var=eps*(2.*data[2]*data[3]+data[5]**2*abs(x0)**2)
        t=np.arccosh(1.+var/(4.*data[6]**2))
        w=np.exp(-t[:,None,:]*(np.arange(y.shape[1])[None,:,None]+.5))
        z+=w*(x0[:,None,:]-z)
    return z

def system(data,m,y,tau=TAU,shared=None,anchor=True,mode='full'):
    if shared is None:shared=mask(data)
    n,K,_=y.shape
    if np.shape(shared)!=(n,) or np.any(shared & ~mask(data)):
        raise ValueError('invalid shared clock metadata')
    if tau<=0. or not np.isfinite(tau):raise ValueError('invalid slow time')
    eps=tau/K
    z=states(data,y,tau,anchor)
    car,e,M,avg,Z,T,U=template(m,mode)
    phase=np.stack([z.real,z.imag],axis=-1)
    q=np.sqrt(2.)*np.einsum('nkia,sia->nksi',phase,car)
    g,d=saturated(q)
    f=np.stack([m*g[...,0]**(m-1)*d[...,0]*g[...,1],
                g[...,0]**m*d[...,1]],-1)
    force=(f[...,None]*e[None,None]).reshape(n,K,S,4)
    force[:,0,0]*=.5
    cur=np.einsum('sij,nksj->nki',M,force)/S
    end=force.mean(2)
    p=cur.copy()
    p[:,1:]+=end[:,:-1]-cur[:,:-1]
    # A has a zero second column for a shared clock.
    A=np.zeros((n,K,4,2))
    zz=1j*data[5][:,None,:]*z
    A[:,:,0::2,0]=zz.real
    A[:,:,1::2,0]=zz.imag
    A[~shared,:,2:,1]=A[~shared,:,2:,0]
    A[~shared,:,2:,0]=0.
    G=A@A.swapaxes(-1,-2)
    d=np.repeat(data[2]*data[3],2,axis=1)[:,None,:,None]
    C=G+d*np.eye(4)
    # X=mean(M_j C_j), V=mean(M_j C_j M_j^T).
    X=avg@G+d*T
    V=(G.reshape(n,K,16)@Z).reshape(n,K,4,4)+d*U
    sigma2=np.repeat(data[6]**2,2,axis=-1)[:,None,:,None]*np.eye(4)
    diagonal=eps*V+sigma2
    diagonal[:,1:]+=eps*(C-X-X.swapaxes(-1,-2)+V)[:,:-1]+sigma2
    lower=eps*(X.swapaxes(-1,-2)-V)[:,:-1]-sigma2
    return diagonal,lower,eps*p,A,M,shared

def direction(data,m,y,tau=TAU,shared=None,anchor=True,mode='full',period=False,check=False):
    """Return standard-normal clock shifts with shape data[8].shape.

    Modes: 'full' uses the actual 16-point displacement readout, 'ramp'
    approximates a full-cycle average, 'phase' truncates only the carrier ripple.
    With period=True, all 32 entries coincide, for period_flow_fast_bounded.parts.
    """
    D,L,p,A,M,shared=system(data,m,y,tau,shared,anchor,mode)
    w=solve(D,L,p,check)
    K=w.shape[1]
    nxt=np.zeros_like(w)
    nxt[:,:-1]=w[:,1:]
    if period:M=M.mean(0,keepdims=True)
    x=nxt[:,:,None,:]+np.einsum('sij,nki->nksj',M,w-nxt)
    v=np.sqrt(tau/(K*S))*np.einsum('nkij,nksi->nkjs',A,x)
    v[shared,:,1,:]=v[shared,:,0,:]
    if period:v=np.broadcast_to(v,data[8].shape).copy()
    if not np.isfinite(v).all():raise ArithmeticError('non-finite direction')
    return np.ascontiguousarray(v)

def labels(data,m,theta,tau=TAU,**opts):
    t=np.broadcast_to(theta,(len(data[0]),)).astype(float).copy()
    y,q,u=simulate(data,m,t,tau)
    v=direction(data,m,y,tau,**opts)
    f=flow.fields(data[:7]+(u,)+data[8:],m,0.,v,tau)
    if max(abs(y-f.y).max(),abs(f.q-q).max())>1.e-8:
        raise ArithmeticError("incorrect null chart")
    raw,center,extra,d,adj=_local(data[2],data[3],data[7],t,q,u,f.uhat,f.covqu,
                                  f.qdot,f.udot,m,tau)
    proj=flow.covariance(f,(np.zeros_like(d),d),(adj,d))
    heat=raw+center+t*proj
    clock=clock_stats(data,v)[0]-f.ell-extra
    scores=dict(path=raw,force=heat,clock=raw+clock,force_clock=heat+clock)
    if not all(np.isfinite(s).all() for s in scores.values()):
        raise ArithmeticError("nonfinite bounded score")
    return y,scores,abs(q).max((1,2,3))
