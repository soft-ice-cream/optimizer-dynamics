"""Deterministic first and second thermal responses of the averaged flow.

The thermal kicks in each cycle are circularized conditionally on the clock.
This makes the quadratic response have exact Gaussian moments computable
without the clock. Arrays are in real [x1,y1,x2,y2] coordinates.
"""
from common import np
from dataclasses import replace
from coframe_system import drift,stack,unstack,Spec,S
from coframe_proxy import asreal
from coframe_harmonic import _phase
from phaseop import frame,clock_std

def second_at(x,t,d):
    """H = .5 D^2 F at x, analytic in the unsaturated resonant tube."""
    a,b=x
    m=d.m
    v=1j*2.**(-.5*(m+1))
    e,f=unstack(np.eye(4)).T
    h=(m-1)*a.conjugate()**max(0,m-2)
    u=(m-1)*(m-2)*a.conjugate()**max(0,m-3)
    first=.5*m*v*t[0]*(u*b*np.outer(e.conj(),e.conj())+
                          h*(np.outer(e.conj(),f)+np.outer(f,e.conj())))
    second=.5*m*(m-1)*v*t[1]*a**max(0,m-2)*np.outer(e,e)
    return np.stack([first.real,first.imag,second.real,second.imag])

def jac(x,t,d):
    y,P,Q=drift(x[None],t[None],d,2)
    return y[0],asreal(P,Q)[0]

def one_step(x,t,d):
    """Midpoint flow, its Jacobian and one half Hessian."""
    h=d.tau/d.K
    v,P=jac(x,t,d)
    H=second_at(x,t,d)
    mid=x+.5*h*v
    f,Q=jac(mid,t,d)
    M=second_at(mid,t,d)
    B=np.eye(4)+.5*h*P
    A=np.eye(4)+h*Q@B
    D=h*(B.T@M@B+.5*h*np.einsum('ia,abc->ibc',Q,H))
    return x+h*f,A,.5*(D+D.swapaxes(1,2))

def rec(P,B,T,M,A,H,R):
    """Gaussian moment recursion for x'=Ax+J z, y'=Ay+H[x+z/2,x+z/2].

    P is cov(x), B=E y, T=cov(y), M_ijk=E[(y_i-B_i)x_j x_k].
    The fresh increment z is independent N(0,R), J=(A+I)/2.
    """
    J=.5*(A+np.eye(4))
    W=P+.25*R
    L=P@A.T+.5*R@J.T
    C=A@M.reshape(4,16)@H.reshape(4,16).T
    JH=(W@H@W).reshape(4,16)
    t=A@T@A.T+C+C.T+2.*JH@H.reshape(4,16).T
    m=np.einsum('ia,abc->ibc',A,A@M@A.T)+2.*L.T@H@L
    p=A@P@A.T+J@R@J.T
    b=A@B+np.einsum('iab,ab->i',H,W)
    return .5*(p+p.T),b,.5*(t+t.T),m

def plan(meta):
    a=meta['a']
    d=meta['d']
    if meta['p']!=4:raise ValueError('Full four-dimensional model required')
    x,t=a['z'][0].copy(),a['t'][0]
    P=np.zeros((4,4))
    B=np.zeros(4)
    M=np.zeros((4,4,4))
    T=np.zeros((4,4))
    R=np.diag(np.repeat(.25*S*d.factors[1]**2,2))
    AA=[]
    HH=[]
    peak=0.
    for k in range(d.K):
        peak=max(peak,abs(x).max()*np.sqrt(2.))
        x,A,H=one_step(x,t,d)
        AA.append(A)
        HH.append(H)
        P,B,T,M=rec(P,B,T,M,A,H,R)
    if peak>=4.:raise ValueError('Averaged reference leaves the polynomial tube')
    if np.max(abs(x-a['last'][0]))>1.e-11:raise ArithmeticError('Flow mismatch')
    _,R0=frame(x[None],P[None])
    W=meta['W']
    R0=R0[0]
    V=R0@P@R0.T
    U=W@T@W.T
    J=np.einsum('ia,abc->ibc',W,R0@M@R0.T)
    J2=J.reshape(4,16)
    residual=U-.5*J2@J2.T
    b=meta['b']
    Q=np.linalg.inv(np.eye(4)+np.outer(b,b))
    lower=np.trace(Q@residual@Q)
    if np.linalg.eigvalsh(residual)[0]<-1.e-13:raise ArithmeticError('Negative bridge variance')
    if np.max(abs(V-np.eye(4)))>1.e-10:raise ArithmeticError('Whitening failed')
    return dict(A=np.stack(AA),H=np.stack(HH),P=P,mean=B,T=T,M=M,L=R0,white=V,
                average=W@B,cov=U,mixed=J,residual=residual,peak=peak,lower=lower,R=R)

def circular(heat,phase,d):
    """Moment-preserving standardization of the actual per-cycle heat kicks."""
    if d.nu==0.:return stack(heat)
    q=phase[:,:,[0,d.m-1]]/S
    a=np.sqrt(1.-q.real)
    l=q.imag/a
    b=np.sqrt(1.+q.real-l*l)
    x=heat.real/a
    y=(heat.imag-l*x)/b
    if not np.isfinite(y).all():raise ArithmeticError('Degenerate conditional heat covariance')
    return stack(x+1j*y)

def samples(meta,slow,heat,phase):
    inc=circular(heat,phase,meta['d'])
    n=len(heat)
    u=np.zeros((n,4))
    v=np.zeros((n,4))
    for k,(A,H)in enumerate(zip(slow['A'],slow['H'])):
        eps=.5*inc[:,k]
        mid=u+eps
        u=mid@A.T+eps
        v=v@A.T+np.einsum('ijk,nj,nk->ni',H,mid,mid)
    return u@slow['L'].T,v@meta['W'].T

def second_moments(G,V,average,b,w):
    """Return centered degree 1--3 coefficients of the Gaussian surrogate."""
    z=G+w[:,None]*b
    U=z[:,:,None]*(.5*z+V)[:,None,:]
    return z+V-average,U+U.swapaxes(1,2)-np.eye(4)-np.outer(b,b),b,1.

def natural(mu,C):
    from gramaudit_phase_erm import encode
    P=np.linalg.inv(C)
    return encode(P@mu,np.eye(4)-P)

def endpoint_features(G,slow):
    H=slow['mixed']
    # E[Q | G] from the second Gaussian chaos of the four endpoint coordinates.
    return slow['average']+.5*(np.einsum('kij,ni,nj->nk',H,G,G)-np.trace(H,axis1=1,axis2=2))
