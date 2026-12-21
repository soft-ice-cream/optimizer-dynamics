"""Endpoint integration in a slowly rotating sensor frame.

The raw sensor signal is rotated linearly about a Wiener-filtered phase.
As the window shrinks at bounded K*tau, a uniformly summable filter leaves
all fixed leading DCT modes of the original experiment unchanged.
"""
from common import np
from scipy.fft import dct,idct
from ends_audit_direct import sensor_rule,slots,clock_rule,_predict
from mixture_limit import spectrum,averaged,D0,V0
from posterior_gate import AMP

def frame(y,m,tau,amp=AMP,moving=True,shrink=1.,bias=True,passes=1):
    n,K,_=y.shape
    a,d=spectrum(K)
    w=K*tau*(a-1./(6*K*K))
    trend=tau*np.sqrt(K)*d
    j=np.arange(1,K)
    link=-np.sqrt(2./K)*K*tau*a*np.cos(np.pi*j/(2*K))
    raw=dct(y,type=2,axis=1,norm='ortho',workers=1)
    mean=y.mean(1)
    rho=np.clip(abs(mean),.2,1.7)
    unit=np.where(abs(mean)>1.e-12,mean/np.maximum(abs(mean),1.e-12),1.+0j)
    z0=raw[:,1:,:]*unit[:,None,:].conj()
    sig2=sensor_rule(z0,rho,w,m,0)[0]
    for k in range(passes):
        cov=D0+V0*(rho*np.array([[1.,m]]))**2
        energy=w[None,:,None]*cov[:,None,:]*shrink
        gain=energy/(energy+sig2.transpose(0,2,1))
        smooth=raw.copy()
        smooth[:,1:,:]*=gain
        pilot=idct(smooth,type=2,axis=1,norm='ortho',workers=1)
        phase=np.unwrap(np.angle(pilot*unit[:,None,:].conj()),axis=1)
        offset=phase.mean(1)
        rel=phase-offset[:,None,:]
        u=unit*np.exp(1j*offset)
        local=u[:,None,:]*np.exp(1j*rel)
        rotated=y*local.conj()
        r=rotated.real.mean(1)
        rho=np.clip(r,.2,1.7)
        z=dct(rotated+1j*rho[:,None,:]*rel,type=2,axis=1,norm='ortho',workers=1)[:,1:,:]
        if k+1<passes:sig2=sensor_rule(z,rho,w,m,0)[0]
    # The linearized radial noise bias of estimating phase from noisy data.
    corr=(1.+(gain*(2.-gain)).sum(1))/K if bias else np.zeros_like(r)
    R=amp*averaged(rho*u,m)*u.conj()
    if moving:
        psi=rel[:,:,1]-m*rel[:,:,0]
        step=tau/K*R[:,None,:]*np.exp(1j*psi[:,:,None]*np.array([1.,-1.]))
        path=np.cumsum(step,axis=1)-step*.5
        change=dct(path,type=2,axis=1,norm='ortho',workers=1)[:,1:,:]
        base=path.mean(1).real
    else:
        change=trend[None,:,None]*R[:,None,:]
        base=.5*tau*R.real
    return z,change,r,trend,w,link,base,corr

def evidence(y,m,tau,*,amp=AMP,moving=True,shrink=1.,bias=True,passes=1,thermal=2,
             clock=3,sensor=7,adaptive=True,boundary=True,drift=True):
    if not (np.iscomplexobj(y) and y.ndim==3 and y.shape[2]==2 and y.shape[1]>=2):
        raise ValueError('Expect [records, periods, 2] complex observations.')
    if m not in (1,2,3) or not tau>0. or not np.isfinite(y).all() or passes<1 or shrink<0.:
        raise ValueError('Invalid design or data.')
    z,h,r,trend,w,link,base,corr=frame(y,m,tau,amp,moving,shrink,bias,passes)
    slot=slots(z,r,w,m,thermal,sensor,adaptive)
    velocity,mass=clock_rule(clock)
    out=_predict(z,h,r,trend,w,link,base,slot,m,tau,velocity,mass,True,boundary,drift,corr)
    if not np.isfinite(out).all():raise ArithmeticError('Invalid endpoint evidence.')
    return out

def predict(y,m,tau,**kwargs):
    """Half log-odds using Y and the known design only."""
    out=evidence(y,m,tau,**kwargs)
    return .5*(out[:,0]-out[:,1])
