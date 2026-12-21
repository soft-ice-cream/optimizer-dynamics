"""Observation-only endpoint logit from a frozen experiment.

All static nuisance parameters are marginalized by deterministic quadrature.
The unknown intercept has the original annular prior in a local chart. This
is a working likelihood on nonlinear records, not an exact likelihood.
"""
from common import np
from math import erfc,sqrt,exp,log,pi
from scipy.fft import dct
from functools import lru_cache
from period_core import njit
from mixture_limit import thermal_nodes,legendre,spectrum,averaged,D0,V0
from posterior_gate import AMP

LO,HI=.018,.16
INNER,OUTER=sqrt(.45),sqrt(1.85)

@lru_cache(None)
def clock_rule(order):
    v,w=legendre(order,.5,1.75)
    if order==1:v[:]=sqrt(V0)
    return v*v,np.log(w)

def sensor_rule(z,radius,w,m,order,adaptive=True):
    """Gauss rule for uniform sensor standard deviation.

    For positive order and adaptive=True use a tangent map of log-sigma
    centered on a high-mode estimate. No support truncation. Order 0 uses
    a plug-in estimate, not sensor marginalization.
    """
    K=z.shape[1]+1
    j=max(0,int(np.sqrt(K))-1)
    vals=z[:,j:,:];h=w[j:].mean()
    clock=V0*(radius*np.array([[1.,m]]))**2*h
    v=np.mean(vals.real**2,axis=1)-D0*h
    u=np.mean(vals.imag**2,axis=1)-D0*h-clock
    k=np.clip(v,LO**2,HI**2)
    weight=(k/(k+clock))**2
    center=np.sqrt(np.clip((v+weight*u)/(1.+weight),LO**2,HI**2))
    if order==0:return center[:,:,None]**2,np.zeros((*center.shape,1))
    if order<2:raise ValueError('Use order 0 (plug-in) or at least two nodes.')
    x,W=legendre(order)
    if not adaptive:
        nodes=LO+(HI-LO)*x
        return np.broadcast_to(nodes**2,(*center.shape,order)),np.broadcast_to(np.log(W),(*center.shape,order))
    h=.82/np.sqrt(K)
    loc=np.log(center)[:,:,None]
    lo=np.arctan((np.log(LO)-loc)/h)
    hi=np.arctan((np.log(HI)-loc)/h)
    u=np.tan(lo+(hi-lo)*x)
    s=np.exp(loc+h*u)
    return s*s,np.log((hi-lo)*h*(1.+u*u)*s*W/(HI-LO))

def slots(z,radius,w,m,thermal,sensor,adaptive):
    D,p=thermal_nodes(thermal)
    a=np.maximum(.055,D/.75);b=np.minimum(.22,D/.18)
    # Conditional damping mean under independent uniform bath and damping.
    g=(b-a)/np.log(b/a) if thermal>1 else np.array([.1375])
    s2,q=sensor_rule(z,radius,w,m,sensor,adaptive)
    n,h=s2.shape[0],s2.shape[-1]
    out=np.empty((n,2,h,thermal,4))
    out[:,:,:,:,0]=D
    out[:,:,:,:,1]=g
    out[:,:,:,:,2]=s2[:,:,:,None]
    out[:,:,:,:,3]=q[:,:,:,None]+np.log(p)
    return out.reshape(n,2,h*thermal,4)

def frame(y,m,tau,amp=AMP,chart='polar',smooth=0):
    """Return DCT modes, deterministic trend and endpoint displacements."""
    n,K,_=y.shape
    a,d=spectrum(K)
    w=K*tau*(a-1./(6*K*K))
    trend=tau*np.sqrt(K)*d
    j=np.arange(1,K)
    link=-np.sqrt(2./K)*K*tau*a*np.cos(np.pi*j/(2*K))
    if chart=='cartesian':
        mean=y.mean(1)
        r=abs(mean)
        unit=np.where(r>1.e-12,mean/np.maximum(r,1.e-12),1.+0j)
        v=y*unit[:,None,:].conj()
    elif chart in ('polar','moving'):
        mag=abs(y)
        r=mag.mean(1)
        phase=np.zeros_like(mag)
        phase[:,1:]=np.cumsum(np.angle(y[:,1:]*y[:,:-1].conj()),axis=1)
        angle=phase.mean(1)
        first=y[:,0,:]
        unit=np.where(abs(first)>1.e-12,first/np.maximum(abs(first),1.e-12),1.+0j)*np.exp(1j*angle)
        rel=phase-angle[:,None,:]
        v=mag+1j*np.clip(r,.2,1.7)[:,None,:]*rel
    else:raise ValueError('Unknown chart.')
    pos=np.clip(r,.2,1.7)*unit
    z=dct(v,type=2,axis=1,norm='ortho',workers=1)[:,1:,:]
    R=amp*averaged(pos,m)*unit.conj()
    if chart=='moving':
        for k in range(smooth):
            alt=rel.copy()
            alt[:,1:]+=rel[:,:-1]*.25
            alt[:,:-1]+=rel[:,1:]*.25
            alt[:,1:]-=rel[:,1:]*.25
            alt[:,:-1]-=rel[:,:-1]*.25
            rel=alt
        psi=rel[:,:,1]-m*rel[:,:,0]
        step=tau/K*R[:,None,:]*np.exp(1j*psi[:,:,None]*np.array([1.,-1.]))
        path=np.cumsum(step,axis=1)-step*.5
        change=dct(path,type=2,axis=1,norm='ortho',workers=1)[:,1:,:]
        base=path.mean(1).real
    else:
        change=trend[None,:,None]*R[:,None,:]
        base=.5*tau*R.real
    return z,change,r,trend,w,link,base

@njit
def _mass(x,s,polar):
    l=(INNER-x)/s;u=(OUTER-x)/s
    if l>=0.:
        prob=.5*(erfc(l/sqrt(2.))-erfc(u/sqrt(2.)))
    else:
        prob=.5*(erfc(-u/sqrt(2.))-erfc(-l/sqrt(2.)))
    if polar:
        prob=x*prob+s/sqrt(2.*pi)*(exp(-.5*l*l)-exp(-.5*u*u))
    return log(max(prob,1.e-300))

@njit
def _logsum(values):
    a=np.max(values)
    x=0.
    for i in range(len(values)):x+=exp(values[i]-a)
    return a+log(x)

@njit
def _predict(z,h,r,trend,w,link,base,slot,m,tau,velocity,logmass,polar,boundary,drift,bias=None):
    n,J=z.shape[:2];K=J+1
    count=slot.shape[2]
    nclock=len(velocity)
    output=np.empty((n,2))
    radial=np.empty((2,count,2))
    variance=np.empty((2,count,J))
    single=np.empty((2,count,2))
    terms=np.empty((nclock*(count*count+1),2))
    radii=np.empty(2)
    for i in range(n):
        loc=0
        for l in range(2):
            radii[l]=min(1.7,max(.2,r[i,l]))
            for k in range(count):
                D=slot[i,l,k,0];sensor=slot[i,l,k,2]
                for j in range(J):variance[l,k,j]=sensor+D*w[j]
        for t in range(nclock):
            speed=velocity[t]
            v1=speed*radii[0]*radii[0]
            v2=speed*m*m*radii[1]*radii[1]
            cross=speed*m*radii[0]*radii[1]
            for l in range(2):
                vl=v1 if l==0 else v2
                for k in range(count):
                    if t==0 or not polar:
                        D=slot[i,l,k,0];g=slot[i,l,k,1]
                        sensor=slot[i,l,k,2]
                        p=radii[l]
                        force=-p*g
                        pos=r[i,l]
                        if polar:
                            force+=.5*D/p
                            pos-=(1. if bias is None else bias[i,l])*.5*sensor/p
                        else:
                            force-=.5*vl/p
                        if not drift:force=0.
                        x=pos-.5*tau*force
                        shift=base[i,l]
                        v=sensor/K+tau*D/3.
                        score=0.;const=slot[i,l,k,3]
                        for j in range(J):
                            a=variance[l,k,j]
                            obs=z[i,j,l].real-force*trend[j]
                            response=h[i,j,l].real
                            score+=obs*response/a
                            const-=.5*(log(a)+(obs*obs+response*response)/a)
                            u=link[j]*D
                            x-=u*obs/a
                            shift-=u*response/a
                            v-=u*u/a
                        radial[l,k,0]=const+score
                        radial[l,k,1]=const-score
                        if boundary:
                            if v<=0.:raise ArithmeticError('Nonpositive intercept variance.')
                            sd=sqrt(v)
                            radial[l,k,0]+=_mass(x-shift,sd,polar)
                            radial[l,k,1]+=_mass(x+shift,sd,polar)
                    score=0.;const=0.
                    for j in range(J):
                        a=variance[l,k,j]+w[j]*vl
                        obs=z[i,j,l].imag;response=h[i,j,l].imag
                        score+=obs*response/a
                        const-=.5*(log(a)+(obs*obs+response*response)/a)
                    single[l,k,0]=radial[l,k,0]+const+score
                    single[l,k,1]=radial[l,k,1]+const-score
            for side in range(2):
                terms[loc,side]=logmass[t]+_logsum(single[0,:,side])+_logsum(single[1,:,side])
            loc+=1
            for k in range(count):
                for q in range(count):
                    score=0.;const=logmass[t]
                    for j in range(J):
                        a=variance[0,k,j];b=variance[1,q,j]
                        x=z[i,j,0].imag;y=z[i,j,1].imag
                        X=h[i,j,0].imag;Y=h[i,j,1].imag
                        D=a*b+w[j]*(v1*b+v2*a)
                        u=b+w[j]*v2;v=a+w[j]*v1;c=-w[j]*cross
                        score+=(x*(u*X+c*Y)+y*(v*Y+c*X))/D
                        const-=.5*(log(D)+(u*(x*x+X*X)+v*(y*y+Y*Y)+2.*c*(x*y+X*Y))/D)
                    terms[loc,0]=radial[0,k,0]+radial[1,q,0]+const+score
                    terms[loc,1]=radial[0,k,1]+radial[1,q,1]+const-score
                    loc+=1
        for side in range(2):output[i,side]=_logsum(terms[:,side])-log(2.)
    return output

def evidence(y,m,tau,*,amp=AMP,chart='polar',smooth=0,thermal=2,clock=3,
             sensor=7,adaptive=True,boundary=True,drift=True):
    """Log densities up to a common constant, with unknown sensor scales."""
    if not (np.iscomplexobj(y) and y.ndim==3 and y.shape[2]==2 and y.shape[1]>=2):
        raise ValueError('Expect [records, periods, 2] complex observations.')
    if m not in (1,2,3)or not tau>0. or not np.isfinite(y).all():
        raise ValueError('Invalid design or data.')
    z,h,r,trend,w,link,base=frame(y,m,tau,amp,chart,smooth)
    slot=slots(z,r,w,m,thermal,sensor,adaptive)
    velocity,mass=clock_rule(clock)
    out=_predict(z,h,r,trend,w,link,base,slot,m,tau,velocity,mass,chart!='cartesian',boundary,drift)
    if not np.isfinite(out).all():raise ArithmeticError('Invalid endpoint evidence.')
    return out

def predict(y,m,tau,**kwargs):
    """Endpoint half log-likelihood ratio. No simulator state is accepted."""
    out=evidence(y,m,tau,**kwargs)
    return .5*(out[:,0]-out[:,1])
