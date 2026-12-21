"""Low-cost period-clock controls based on averaged resonance invariants.

At fixed Y and parameters the direction never sees clock increments. A
shared-clock flag is treated as a static experimental condition. The scalar
OU smoothers below only choose controls. They never replace the actual
finite-step physical likelihood or the force derivatives.
"""
from common import np
from math import pi,sin,exp,sqrt
from numba import njit
from period_core import S,TAU
from period_shift import mask,smooth,velocity
from period_flow_fast_bounded import parts

@njit
def _smooth(u,origin,stationary,phi,process,noise,P):
    # Measurements represent period centres. The initial physical state is
    # known only to the teacher, hence the first prediction spans half a step.
    x=origin;v=0.
    for k in range(len(u)):
        if k==0:
            x=stationary+sqrt(phi)*(x-stationary)
            v=process/(1.+phi)
        else:
            x=stationary+phi*(x-stationary)
            v=process+phi*phi*v
        gain=v/(v+noise)
        x+=gain*(u[k]-x);v*=1.-gain
        u[k]=x;P[k]=v
    for k in range(len(u)-2,-1,-1):
        gain=phi*P[k]/(process+phi*phi*P[k])
        u[k]+=gain*(u[k+1]-(stationary+phi*(u[k]-stationary)))

@njit
def _higher(m,A,v):
    # Gaussian E|z+noise|^(2m), independent quadratures with variance v.
    b=2.*v
    if m==1:return A+b
    if m==2:return A*A+4*A*b+2*b*b
    return A**3+9*A*A*b+18*A*b*b+6*b**3

@njit
def _invariant(q,p,F,gam,det,nu,sig,shared,m,tau,theta,y,attenuation):
    n,K=y.shape[:2]
    eps=tau/K;root=sqrt(eps/S);kappa=2.**(-.5*(m+1))
    M=S//2
    grid=1.-1./M**2
    out=np.empty((n,K,2))
    A0=np.empty(2);D=np.empty(2);meas=np.empty(2)
    obs=np.empty((3,K));P=np.empty(K)
    for i in range(n):
        for l in range(2):
            A0[l]=.5*(q[i,l]**2+p[i,l]**2)
            D[l]=F[i,l]*gam[i,l]
            image=1./(2*M*M*sin(2*pi*(1 if l==0 else m)/M)**2)
            meas[l]=sig[i,l]**2+.5*eps*nu[i,l]**2*A0[l]*image
        a=A0[0];b=A0[1]
        z=complex(q[i,0],p[i,0])/sqrt(2.)
        w=complex(q[i,1],-p[i,1])/sqrt(2.)
        c0=(z**m*w).real
        g0=nu[i,0];g1=nu[i,1]
        cross=g0*g1 if shared[i] else 0.
        phase=(m*g0-g1)**2 if shared[i] else m*m*g0*g0+g1*g1
        rate=m*gam[i,0]+gam[i,1]+.5*phase
        spread=a**m*b
        for l in range(2):
            x=A0[l]
            corr=exp(grid*nu[i,l]**2*eps/6.) if attenuation else 1.
            for k in range(K):
                obs[l,k]=corr*(abs(y[i,k,l])**2-2*sig[i,l]**2)
            phi=exp(-2*gam[i,l]*eps)
            bp=2*kappa*theta[i]*(m if l==0 else 1.)
            Q=F[i,l]*x*(1.-phi*phi)+.5*(eps*bp)**2*spread
            R=4.*meas[l]*(x+meas[l])
            _smooth(obs[l],x,F[i,l],phi,max(1.e-12,Q),R,P)
        # Relative-phase diffusion cancels exactly when m*nu1=nu2 and shared.
        corr=exp(grid*(2*m*cross-m*(m-1)*g0*g0)*eps/12.) if attenuation else 1.
        for k in range(K):
            obs[2,k]=(y[i,k,0].conjugate()**m*y[i,k,1]).real*corr
        phi=exp(-rate*eps)
        var=m*m*D[0]*a**(m-1)*b+D[1]*a**m+.5*phase*spread
        Q=var*(1.-phi*phi)/(2*rate)+.5*((det[i,1]-m*det[i,0])*eps)**2*spread
        R=.5*(_higher(m,a,meas[0])*(b+2.*meas[1])-spread)
        _smooth(obs[2],c0,0.,phi,max(1.e-12,Q),max(1.e-12,R),P)
        for k in range(K):
            x=max(0.,obs[0,k]);w2=max(0.,obs[1,k])
            bound=sqrt(x**m*w2)
            factor=root*kappa*min(bound,max(-bound,obs[2,k]))
            if shared[i]:
                v=factor*(m*g0/D[0]+g1/D[1])/(1.+g0*g0*x/D[0]+g1*g1*w2/D[1])
                out[i,k,0]=v;out[i,k,1]=v
            else:
                out[i,k,0]=factor*m*g0/(D[0]+g0*g0*x)
                out[i,k,1]=factor*g1/(D[1]+g1*g1*w2)
    return out

def invariant(data,m,theta,y,tau=TAU,attenuation=True):
    """Return per-period standard-clock directions [n,K,2]."""
    n=len(data[0])
    if m not in (1,2,3) or tau<=0 or not np.isfinite(tau):raise ValueError('Invalid m or tau')
    if (len(data)!=10 or any(z.shape!=(n,2) for z in data[:7])
            or data[8].ndim!=4 or data[8].shape[2:]!=(2,S)
            or y.shape!=data[8].shape[:3] or not np.iscomplexobj(y)):
        raise ValueError('Expected matched physical data and complex observations')
    t=np.array(np.broadcast_to(theta,(n,)),dtype=float,copy=True)
    ans=_invariant(*data[:7],mask(data),int(m),float(tau),t,y,bool(attenuation))
    if not np.isfinite(ans).all():raise ArithmeticError('Nonfinite clock direction')
    return ans

def controls(data,m,theta,tau=TAU):
    """Comparison controls. All coefficients use Y and fixed prior variables only."""
    y,raw,heat,coef,peak=parts(data,m,theta,tau)
    shared=mask(data)
    scale=np.sqrt(tau/(S*y.shape[1]))
    def contract(v):return np.einsum('nkl,nkl->n',coef,v)
    sm=scale*velocity(smooth(data,y,tau),data,m,shared=shared)
    plain=scale*velocity(y,data,m,shared=shared)
    inv=invariant(data,m,theta,y,tau)
    bare=invariant(data,m,theta,y,tau,attenuation=False)
    v=np.where(shared[:,None,None],inv,sm)
    return y,dict(path=raw,heat=heat,smooth=heat+contract(sm),raw_clock=heat+contract(plain),
                  invariant=heat+contract(inv),bare=heat+contract(bare),hybrid=heat+contract(v)),peak
