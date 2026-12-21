"""Per-record learned or analytic nuisance nodes in legacy physical solvers."""
from common import np
from period_core import njit,TAU
from posterior_gate import AMP
import ends_geo_model as model
from ends_audit_direct import _predict
from ends_audit_local import frame
import ends_geo_slots as slots
import gainlocal

@njit
def _rows(obs,r,mom,drv,moves,slot,velocity,mass,tau,m,band,cut,span,uniform,wrap,blur,jacobian,dephase):
    n=len(obs)
    out=np.empty((n,2*velocity.shape[1]*slot.shape[2]**2,13))
    for i in range(n):
        out[i]=gainlocal.solve(obs[i:i+1],r[i:i+1],mom[i:i+1],drv[i:i+1],moves[i:i+1],
                slot[i:i+1],velocity[i],mass[i],tau,m,band,cut,span,uniform,wrap,blur,jacobian,dephase)[0]
    return out

def solve(p,gg,slot,velocity,mass,tau,m,*,band=True,cut=1.3,span=.75,uniform=True,wrap=True,
          blur=1.,jacobian=1.,dephase=1.):
    n=len(p['obs'])
    if (slot.ndim!=4 or slot.shape[:2]!=(n,2)or slot.shape[-1]!=4 or slot.shape[2]<1 or
        velocity.ndim!=2 or velocity.shape[0]!=n or velocity.shape[1]<1 or velocity.shape!=mass.shape
        or min(slot[:,:,:,:3].min(),velocity.min())<=0. or tau<=0. or m not in (1,2,3)):
        raise ValueError('Bad node shape or support.')
    z=_rows(p['obs'],p['r'],*gg,slot,velocity,mass,tau,m,band,cut,span,uniform,wrap,blur,jacobian,dephase)
    if not np.isfinite(z).all()or np.max(abs(z[:,:,6]))>1.00001:
        raise ArithmeticError('Invalid mixture.')
    return z

def potential(y,m,tau=TAU,*,amp=AMP,phase_passes=2,within=True,response=True,radial='smooth',
              band=True,cut=1.3,span=.75,uniform=True,wrap=True,blur=1.,jacobian=1.,dephase=1.,
              factory=slots.from_pilot,**options):
    """Use observation-adapted nodes with the original two-gain solver.

    Defaults include two passes and dephasing, as in gainlocal_screen.
    The factory takes p,m,tau,amp,law,cut and optional quadrature settings.
    """
    p=model.chart(y,m,tau,radial=radial,phase_passes=phase_passes)
    gg=model.geometry(p,m,tau,within=within,response=response,amp=amp)
    fit=factory(p,m,tau,amp=amp,law='square',cut=cut,**options)
    z=solve(p,gg,*fit,tau,m,band=band,cut=cut,span=span,uniform=uniform,wrap=wrap,
            blur=blur,jacobian=jacobian,dephase=dephase)
    return z,p

def equation(y,m,tau=TAU,**kw):
    return potential(y,m,tau,**kw)[0]

@njit
def _local(z,h,r,trend,w,link,base,bias,slot,m,tau,velocity,mass,boundary,drift):
    out=np.empty(len(z))
    for i in range(len(z)):
        v=_predict(z[i:i+1],h[i:i+1],r[i:i+1],trend,w,link,base[i:i+1],slot[i:i+1],
                   m,tau,velocity[i],mass[i],True,boundary,drift,bias[i:i+1])
        out[i]=.5*(v[0,0]-v[0,1])
    return out

def local(args,fit,m,tau,*,boundary=True,drift=True):
    v=_local(*args,fit[0],m,tau,fit[1],fit[2],boundary,drift)
    if not np.isfinite(v).all():raise ArithmeticError('Invalid log odds.')
    return v

def predict(y,m,tau,*,amp=AMP,passes=1,boundary=True,drift=True,**kw):
    args=frame(y,m,tau,amp=amp,passes=passes)
    fit=slots.from_frame(*args[:5],m,law='binary',**kw)
    return local(args,fit,m,tau,boundary=boundary,drift=drift)

import ends_geo_linear as implicit
from mixture_limit import legendre

@njit
def _implicit(obs,phase,r,mom,drv,moves,grad,slot,vel,mass,delta,logw,tau,m):
    n=len(obs)
    out=np.empty(n)
    for i in range(n):
        a=implicit._solve(obs[i:i+1],phase[i:i+1],r[i:i+1],mom[i:i+1],drv[i:i+1],
                moves[i:i+1],grad[i:i+1],slot[i:i+1],vel[i],mass[i],delta,logw,tau,m,
                True,1.,1.,1.,1.,1.,1.)
        out[i]=.5*(a[0,0]-a[0,1])
    return out

def nonlinear(p,gg,fit,m,tau,*,detune=7,amp=AMP):
    delta,mass=legendre(detune,-1.3,1.3)
    grad=implicit._gradient(p['r'],p['phase'],m,amp,tau/p['obs'].shape[1])
    f=_implicit(p['obs'],p['phase'],p['r'],*gg,grad,*fit,delta,np.log(mass),tau,m)
    if not np.isfinite(f).all():raise ArithmeticError('Invalid nonlinear odds.')
    return f

def high(y,m,tau,*,amp=AMP,phase_passes=1,detune=7,factory=slots.from_pilot,**options):
    p=model.chart(y,m,tau,phase_passes=phase_passes)
    gg=model.geometry(p,m,tau,amp=amp)
    fit=factory(p,m,tau,law='binary',amp=amp,**options)
    return nonlinear(p,gg,fit,m,tau,detune=detune,amp=amp)
