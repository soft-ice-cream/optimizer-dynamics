"""Observation-adapted quadrature for thermal and measurement noise.

A private frozen radial/angular working density for each channel is used
as a reference measure.  Lanczos quadrature of its conditional nuisance
laws is combined with the inverse reference density at the nodes.
No hidden state, endpoint or simulator innovations are used here.
"""
from math import log,exp
from common import np
from scipy.fft import dct
from scipy.special import logsumexp
from functools import lru_cache
from period_core import njit
from posterior_gate import AMP
from ends_audit_direct import LO,HI,clock_rule
from mixture_limit import spectrum,thermal_nodes,legendre,V0
import ends_geo_model as model
import ends_geo_linear as implicit

@lru_cache(None)
def _prior(count):
    a,v=legendre(count,log(LO),log(HI))
    return a,np.log(v*(log(HI)-log(LO))/(HI-LO))+a

def _damping(D):
    a=np.maximum(.055,D/.75)
    b=np.minimum(.22,D/.18)
    z=(b-a)/a
    return a*np.divide(z,np.log1p(z),out=np.ones_like(z),where=z>0.)

def _change(pilot,m,tau,amp):
    a=pilot['r']
    h=tau/a.shape[1]
    u=a[:,:,0];v=a[:,:,1]
    phi=pilot['phase'][:,:,1]-m*pilot['phase'][:,:,0]
    resp=np.stack([m*u**(m-1)*v*np.exp(1j*phi),u**m*np.exp(-1j*phi)],axis=-1)
    delta=1j*h*amp*2.**(-.5*(m+1))*resp
    path=np.cumsum(delta,axis=1)-.5*delta
    return dct(path,type=2,norm='ortho',axis=1,workers=1)[:,1:]

@njit
def _logq(z,w,trend,h,r,noise,diff,damp,m,tangent,shift):
    # noise shape [n, 2, D candidates, sigma candidates].
    n,L,d,s=noise.shape
    out=np.empty((n,L,d,s))
    for i in range(n):
        for l in range(L):
            radius=r[i,l]
            speed=V0*radius**2*(1. if l==0 else m*m)
            for p in range(d):
                D=diff[i,l,p]
                drift=-damp[i,l,p]*radius+.5*D/radius
                for k in range(s):
                    sig=noise[i,l,p,k]
                    base=dot=0.
                    for j in range(len(w)):
                        a=sig+D*w[j]
                        x=z[i,j,l].real-drift*trend[j]
                        u=h[i,j,l].real*shift
                        base+=log(a)+(x*x+u*u)/a
                        dot+=x*u/a
                        if tangent>0.:
                            b=a+speed*w[j]
                            y=z[i,j,l].imag
                            v=h[i,j,l].imag*shift
                            base+=tangent*(log(b)+(y*y+v*v)/b)
                            dot+=tangent*y*v/b
                    out[i,l,p,k]=-.5*base+abs(dot)+log(1.+exp(-2.*abs(dot)))-log(2.)
    return out

def _rule(x,q,count,power):
    """Log support x and unnormalized log masses q, over the final axis."""
    norm=logsumexp(q,axis=-1,keepdims=True)
    v=np.sqrt(np.exp(q-norm))
    f=x if power==0. else np.exp(power*x)
    if count==1:
        out=(v*v*f).sum(-1,keepdims=True)
        return out if power==0. else np.log(out)/power,norm
    if not 1<count<=f.shape[-1]:
        raise ValueError('Invalid quadrature degree.')
    T=np.zeros((*q.shape[:-1],count,count))
    rest=0.
    for j in range(count):
        z=f*v-rest
        a=T[...,j,j]=(z*v).sum(-1)
        if j+1<count:
            z-=a[...,None]*v
            b=np.maximum(np.linalg.norm(z,axis=-1),1.e-14)
            T[...,j,j+1]=T[...,j+1,j]=b
            rest=b[...,None]*v
            v=z/b[...,None]
    out,U=np.linalg.eigh(T)
    lo=np.min(f,axis=-1,keepdims=True)
    hi=np.max(f,axis=-1,keepdims=True)
    out=np.clip(out,lo,hi)
    logmass=norm+np.log(np.maximum(U[...,0,:]**2,1.e-300))
    return out if power==0. else np.log(out)/power,logmass

def candidates(pilot,m,tau,*,amp=AMP,thermal=2,sensor=1,dense=24,tangent=.8,shift=1.,
               prior_order=0,power=0.,heat_power=0.):
    z=pilot['z'];w=pilot['w'];n=len(z);K=z.shape[1]+1
    trend=tau*np.sqrt(K)*spectrum(K)[1]
    r=np.clip(pilot['average'],.2,1.7)
    h=_change(pilot,m,tau,amp)
    def density(x,D):
        s=np.broadcast_to(np.exp(2*x),(*D.shape,x.shape[-1]))
        return _logq(z,w,trend,h,r,s,D,_damping(D),m,tangent,shift)
    x,q=_prior(dense)
    D0,wt=thermal_nodes(prior_order or thermal)
    D=np.broadcast_to(D0,(n,2,len(D0)))
    logq=density(x,D)+q
    if prior_order:
        ref=logsumexp(logq,axis=-1)
        d,dmass=_rule(np.log(D0),ref+np.log(wt),thermal,heat_power)
        D=np.exp(d)
        logq=density(x,D)+q
        dmass=dmass-logsumexp(logq,axis=-1)
    else:dmass=np.log(wt)
    nodes,mass=_rule(x,logq,sensor,power)
    slot=np.empty((n,2,thermal,sensor,4))
    slot[...,0]=D[...,None]
    slot[...,1]=_damping(D)[...,None]
    slot[...,2]=np.exp(2*nodes)
    slot[...,3]=mass+dmass[...,None]-density(nodes,D)
    return slot.reshape(n,2,thermal*sensor,4)

def score(pilot,geom,slot,m,tau,*,amp=AMP,clock=2,detune=5,boundary=True,
          jacobian=1.,linear=1.,atten=1.,bridge=1.,variance=1.,refine=1.):
    if detune>0:delta,dweight=legendre(detune,-1.3,1.3)
    else:delta,dweight=np.array([0.]),np.array([1.])
    speed,mass=clock_rule(clock)
    grad=implicit._gradient(pilot['r'],pilot['phase'],m,amp,tau/pilot['obs'].shape[1])
    out=implicit._solve(pilot['obs'],pilot['phase'],pilot['r'],*geom,grad,slot,
                 speed,mass,delta,np.log(dweight),tau,m,boundary,jacobian,
                 linear,atten,bridge,variance,refine)
    if not np.isfinite(out).all():raise ArithmeticError('Invalid endpoint evidence.')
    return out

def evidence(y,m,tau,*,amp=AMP,within=True,response=True,bias=1.,phase='filter',
             radial='smooth',radius_blur=1.,shrink=1.,radial_gain=1.,
             thermal=2,sensor=1,dense=24,tangent=.8,shift=1.,prior_order=0,
             power=0.,heat_power=0.,**kwargs):
    pilot=model.chart(y,m,tau,phase=phase,radial=radial,radius_blur=radius_blur,
                      shrink=shrink,radial_gain=radial_gain)
    geom=model.geometry(pilot,m,tau,within=within,response=response,amp=amp,bias=bias)
    slot=candidates(pilot,m,tau,amp=amp,thermal=thermal,sensor=sensor,dense=dense,
                  tangent=tangent,shift=shift,prior_order=prior_order,
                  power=power,heat_power=heat_power)
    return score(pilot,geom,slot,m,tau,amp=amp,**kwargs)

def predict(y,m,tau,**kwargs):
    out=evidence(y,m,tau,**kwargs)
    return .5*(out[:,0]-out[:,1])
