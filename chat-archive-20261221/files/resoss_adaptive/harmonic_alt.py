"""Classical harmonic front ends and exact discrete second moments. No labels or fitting."""
from functools import lru_cache
import numpy as np
from scipy.linalg import eigh
from scipy.special import log_ndtr

S=32;P=16;T=12;N=P*T;L=2*N
W=2.*np.pi/P
K=np.arange(N,dtype=float)
C=np.column_stack((np.cos(W*K),np.sin(W*K)))
J=np.array([[0.,1.],[-1.,0.]])
E=np.diag([0.,1.])
CD=K[:,None]*(C@J)
A=CD/S-C@E/(2*S*np.tan(W/2.))
Z=A-C@np.linalg.solve(C.T@C,C.T@A)
T0=(K-(N-1)/2.)/P
FIT=np.column_stack((C,T0[:,None]*C))
LEFT=np.linalg.solve(FIT.T@FIT,FIT.T).T
FRAME=np.kron(np.eye(T),C[:P]/np.sqrt(P/2.))
V=np.column_stack((np.cos(.5*W*np.arange(L)),np.sin(.5*W*np.arange(L))))
SIG_LO=.018;SIG_HI=.16
NOISE=P*(SIG_LO**2+SIG_LO*SIG_HI+SIG_HI**2)/3.
INIT=1.15

def samples(y):
    y=np.asarray(y)
    if y.ndim==3 and y.shape[1:]==(T,P):y=y.reshape(len(y),N)
    if y.ndim!=2 or y.shape[1]!=N or np.iscomplexobj(y) or not np.isfinite(y).all():
        raise ValueError('Expected finite scalar waveforms [count,192] or [count,12,16]')
    return np.asarray(y,dtype=float)

def _power(z):return np.einsum('bi,bi->b',z,z)

def fourier(y):
    """A conventional complex Fourier coefficient, its derivative and fit residual power."""
    y=samples(y)
    e=np.exp(-1j*W*K)
    z=y@e
    d=y@(-1j*K*e)
    return z,d,_power(y)-abs(z)**2/(N/2.)

def unpack_fourier(z,d,sse):
    cy=np.column_stack((z.real,-z.imag))
    dy=np.column_stack((d.real,-d.imag))
    return cy,dy/S-cy@E/(2*S*np.tan(W/2.)),sse+abs(z)**2/(N/2.)

def fit(y):
    """Least-squares intercept, centered sine and cosine slopes, residual energy."""
    y=samples(y)
    z=y@LEFT
    return z,_power(y-z@FIT.T)

def unpack_fit(z,sse):
    return z@(FIT.T@C),z@(FIT.T@A),sse+np.einsum('bi,ij,bj->b',z,FIT.T@FIT,z)

def prior_rule(n):
    u,v=np.polynomial.legendre.leggauss(n)
    gamma,delta,speed=np.meshgrid(.1375+.0825*u,1.3*u,1.125+.625*u,indexing='ij')
    weights=np.einsum('i,j,k->ijk',v,v,v).ravel()/8.
    return gamma.ravel(),delta.ravel(),speed.ravel(),weights

@lru_cache(6)
def discrete(eps,order=5):
    """Integrate a 32-step random rotation exactly in its first two moments.

    Return D=E[q|x0] matrix, G=E[q q^T], B the mean impulse response
    (equal to E[q u^T]/eps on observed rows), conditional
    covariance polynomial coefficients O with monomials [1,q0^2,p0^2,q0*p0].
    Only the static gamma, delta and clock integrals use quadrature.
    """
    if not np.isfinite(eps) or eps<0.:raise ValueError('Expected epsilon >= 0')
    gamma,delta,speed,w=prior_rule(order)
    h=eps/S
    drift=np.exp(-2.*gamma*h)
    bath=-.465*np.expm1(-4.*gamma*h)
    angle=.5*W+delta*h
    c,s=np.cos(angle),np.sin(angle)
    z=np.exp(-.5*h*speed**2)
    c2=(c*c-s*s)*z**4
    s2=(2.*c*s)*z**4
    # Row 0 of the powers of the mean transition.
    F=np.empty((L,len(w),2))
    F[0,:,0]=1.;F[0,:,1]=0.
    # Coefficients of the three symmetric second moments.
    M=np.empty((L,len(w),4,2))
    q=np.zeros((len(w),4));p=np.zeros_like(q);b=np.zeros_like(q)
    q[:,1]=1.;p[:,2]=1.;b[:,3]=1.
    for i in range(L):
        M[i,:,:,0]=q;M[i,:,:,1]=b
        if i==L-1:break
        a,d=F[i,:,0],F[i,:,1]
        F[i+1,:,0]=z*(a*c-d*s)
        F[i+1,:,1]=z*drift*(a*s+d*c)
        p=p*drift[:,None]**2
        p[:,0]+=bath
        b=b*drift[:,None]
        half=.5*(q+p);dif=.5*(q-p)
        inc=c2[:,None]*dif+s2[:,None]*b
        b=c2[:,None]*b-s2[:,None]*dif
        q=half+inc;p=half-inc
    D=np.einsum('lwi,w->li',F,w)
    # Entry at lag r and time t is E[q_(t+r) q_t].
    H=(F[:,:,0]*w)@M[:,:,:,0].transpose(1,0,2).reshape(len(w),-1)
    H+=(F[:,:,1]*w)@M[:,:,:,1].transpose(1,0,2).reshape(len(w),-1)
    k=np.arange(L)
    lag=k[:,None]-k[None,:]
    low=np.minimum(k[:,None],k[None,:])
    O=H.reshape(L,L,4)[abs(lag),low].transpose(2,0,1).copy()
    G=O[0]+INIT*(O[1]+O[2])
    O[1]-=np.outer(D[:,0],D[:,0])
    O[2]-=np.outer(D[:,1],D[:,1])
    O[3]-=np.outer(D[:,0],D[:,1])+np.outer(D[:,1],D[:,0])
    B=-D[np.maximum(lag,0),1]/S
    B[:,0]*=.5
    for a in (D,G,B,O):a.flags.writeable=False
    return D,G,B,O

@lru_cache(6)
def operator(eps,order=5):
    D,G,B,O=discrete(eps,order)
    signal=G[::2,::2]
    sigma=signal+NOISE*np.eye(N)
    cross=B[::2]@G[:,::2]
    derivative=cross+cross.T
    eig,U=eigh(derivative,sigma,check_finite=False)
    perm=np.argsort(-abs(eig))
    return signal,sigma,derivative,eig[perm],U[:,perm]

def bilinear(y,eps,rank=5):
    """Globally best bilinear edge statistic with a shared rank-r linear encoder."""
    _,_,_,eig,U=operator(eps)
    c=samples(y)@U[:,:rank]
    return c,.5*eig[None,:rank]*c

@lru_cache(28)
def quadratic(eps,mode):
    signal,sigma,_,_,_=operator(eps)
    if mode=='raw':H=np.eye(N)-C@C.T/(N/2.)
    elif mode=='frame':H=np.eye(N)-FRAME@FRAME.T
    elif mode=='gls':
        W0=np.linalg.inv(sigma)
        H=W0.T@W0
    elif mode=='constant':
        return None,NOISE
    else:raise ValueError(mode)
    H/=np.trace(H)
    return H,float(np.sum(H*signal))

@lru_cache(36)
def prepare(eps,basis):
    D,G,B,O=discrete(eps)
    sig,_,d,_,U=operator(eps)
    if basis=='ls':X=FIT
    elif basis=='top':X=U[:,:4]
    elif basis=='ends':
        X=np.column_stack(((K<32)[:,None]*C,(K>=160)[:,None]*C))
    elif basis=='split':
        X=np.column_stack(((K<96)[:,None]*C,(K>=96)[:,None]*C))
    elif basis=='frame':X=FRAME
    else:raise ValueError(basis)
    # Orthonormal columns make projected white sensor covariance scalar.
    H=np.linalg.qr(X,mode='reduced')[0]
    K0=H.T@B[::2]
    OX=O[:,:,::2]@H
    J0=H.T@D[::2]
    B0=K0@D
    return H,H.T@sig@H,H.T@d@H,J0,B0,H.T@OX[:,::2],K0@OX

def encode(y,eps,basis='ls',energy='gls'):
    y=samples(y)
    H=prepare(eps,basis)[0]
    W0,bias=quadratic(eps,energy)
    rho=(np.full(len(y),bias) if W0 is None else
         np.clip(np.einsum('bi,bi->b',y@W0,y)-bias,P*SIG_LO**2,P*SIG_HI**2))
    return y@H,rho

def _solve(V,b):
    return np.linalg.solve(V,b[...,None])[...,0]

def reduced(z,rho,eps,basis='ls',mode='linear',order=14):
    H,S0,A0,D,B,O,U=prepare(eps,basis)
    I=np.eye(H.shape[1])
    if mode=='linear':
        a=_solve(S0[None]+rho[:,None,None]*I,z)
        return a,.5*(a@A0)
    if mode=='cubature':return _grid(z,rho,D,B,O,U,order)
    if mode not in ('gls','mills'):raise ValueError(mode)
    # Two plug-in covariance updates with a flat or truncated annulus prior.
    x=z@np.linalg.pinv(D).T
    for step in range(2):
        f=_poly(x)
        V=np.einsum('bi,ijk->bjk',f,O)+rho[:,None,None]*I
        R=np.linalg.inv(V)
        T0=D.T@R
        P0=np.linalg.inv(T0@D)
        est=np.einsum('bij,bj->bi',P0@T0,z)
        if mode=='mills':
            norm=np.linalg.norm(est,axis=1)
            unit=est/np.maximum(norm,1.e-16)[:,None]
            Pu=np.einsum('bij,bj->bi',P0,unit)
            sd=np.sqrt(np.maximum(1.e-19,np.einsum('bi,bi->b',Pu,unit)))
            a=(norm-np.sqrt(.9))/sd
            b=(np.sqrt(3.7)-norm)/sd
            def mills(z):return np.exp(-.5*z*z-.5*np.log(2*np.pi)-log_ndtr(z))
            est+=Pu*((mills(a)-mills(b))/sd)[:,None]
        x=est
    r=np.einsum('bij,bj->bi',R,z-x@D.T)
    m=x@B.T+np.einsum('bi,ijk,bk->bj',f,U,r)
    return m,r

def _poly(x):
    a,b=x.T
    return np.column_stack((np.ones(len(a)),a*a,b*b,a*b))

@lru_cache(8)
def _annulus(order):
    t,w=np.polynomial.legendre.leggauss(order)
    r=np.sqrt(2.3+1.4*t)
    phi=np.arange(order*6)*2*np.pi/(6*order)
    v=np.column_stack((np.cos(phi),np.sin(phi)))
    x=(r[:,None,None]*v[None]).reshape(-1,2)
    return x,np.log(np.repeat(w,len(phi)))

def _grid(z,rho,D,B,O,U,order):
    # Cubature over x0, with a moment-matched Gaussian prior for the
    # fluctuating path conditional on x0 and a plug-in measurement variance.
    x,lw=_annulus(order)
    f=_poly(x)
    V=np.einsum('bi,ijk->bjk',f,O)
    V=.5*(V+V.transpose(0,2,1))
    eig,v=np.linalg.eigh(V)
    if eig.min()<-1.e-8:raise ArithmeticError('Inconsistent conditional covariance')
    eig=np.maximum(0.,eig)
    mu=x@D.T
    dst=x@B.T
    R=np.einsum('bi,ijk->bjk',f,U)
    m=np.empty_like(z);r=np.empty_like(z)
    for a in range(0,len(z),64):
        sl=slice(a,a+64)
        diff=z[sl,None]-mu
        var=eig[None]+rho[sl,None,None]
        proj=np.einsum('bji,jik->bjk',diff,v)
        lt=lw-.5*np.sum(np.log(var)+proj*proj/var,axis=2)
        prob=np.exp(lt-lt.max(1,keepdims=True))
        prob/=prob.sum(1,keepdims=True)
        alpha=np.einsum('bjk,jik->bji',proj/var,v)
        score=prob[:,:,None]*alpha
        m[sl]=prob@dst+np.einsum('jik,bjk->bi',R,score)
        r[sl]=score.sum(1)
    return m,r

def finite(y,eps,basis='ls',energy='gls',mode='cubature',order=14):
    return reduced(*encode(y,eps,basis,energy),eps,basis,mode,order)
