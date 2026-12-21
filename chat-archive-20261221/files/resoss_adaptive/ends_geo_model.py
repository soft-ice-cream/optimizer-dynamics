"""Y-only local polar chart and the nominal within-period response.

The geometry linearizes the physical 32-step simulator at an observable
smooth radius/phase pilot. It returns process-noise covariances for a
block Gaussian working likelihood, not a new law for the physical model.
"""
from common import np
from math import pi,sqrt,cos,sin
from functools import lru_cache
from scipy.fft import dct,idct
from period_core import njit,S,quadrature
from period_bounded import derivatives
from posterior_gate import AMP
from mixture_limit import spectrum,D0,V0
from mixture_limit_mh import impulse
from mixture_limit_block import interval
from ends_audit_direct import sensor_rule,slots

def chart(y,m,tau,*,phase='filter',radial='smooth',shrink=1.,radius_noise=1.,
          radial_gain=1.,radius_blur=1.,phase_passes=1):
    """Estimate slowly moving amplitudes and angles from demodulated Y."""
    if (not np.iscomplexobj(y) or y.ndim!=3 or y.shape[2]!=2 or y.shape[1]<2
           or m not in (1,2,3) or not tau>0 or not np.isfinite(y).all()):
        raise ValueError('Expected finite complex [records, periods, 2] measurements.')
    n,K,_=y.shape
    eps=tau/K
    w=K*tau*(spectrum(K)[0]-1./(6.*K*K))
    mean=y.mean(1)
    raw=dct(y,type=2,axis=1,norm='ortho',workers=1)
    rho=np.clip(abs(mean),.2,1.7)
    unit=np.where(abs(mean)>1.e-12,mean/np.maximum(abs(mean),1.e-12),1.+0j)
    z0=raw[:,1:,:]*unit[:,None,:].conj()
    sig2=sensor_rule(z0,rho,w,m,0)[0]
    omega=np.array([[1.,m]])
    for it in range(phase_passes):
        energy=w[None,:,None]*(D0+V0*(rho*omega)**2)[:,None,:]*shrink
        gain=energy/(energy+sig2.transpose(0,2,1))
        pilot=raw.copy()
        pilot[:,1:]*=gain
        phasor=idct(pilot,type=2,axis=1,norm='ortho',workers=1)
        if phase=='direct':
            phasor=y
            gain=np.ones_like(gain)
        elif phase!='filter':
            raise ValueError('Unknown phase pilot.')
        offset=np.unwrap(np.angle(phasor*unit[:,None,:].conj()),axis=1)
        angle=np.angle(unit)[:,None,:]+offset
        axis=np.exp(1j*angle)
        aligned=y*axis.conj()
        r=aligned.real.mean(1)
        rho=np.clip(r,.2,1.7)
        z=dct(aligned+1j*rho[:,None,:]*(offset-offset.mean(1,keepdims=True)),
               type=2,axis=1,norm='ortho',workers=1)[:,1:,:]
        sig2=sensor_rule(z,rho,w,m,0)[0]
    df=(1.+(gain*(2.-gain)).sum(1))/K
    if radial=='fixed':
        rr=np.broadcast_to(rho[:,None,:],y.shape).copy()
    elif radial in ('smooth','raw'):
        f=w[None,:,None]*D0*radial_gain
        k=f/(f+sig2.transpose(0,2,1))
        mag=aligned.real
        if radial=='smooth':
            coeff=dct(mag,type=2,axis=1,norm='ortho',workers=1)
            coeff[:,1:]*=k
            mag=idct(coeff,type=2,axis=1,norm='ortho',workers=1)
        # First sensor Rice bias and Brownian motion blur. The latter is
        # half the average within-period variance around the time mean.
        corr=.5*df*sig2[:,:,0]/rho
        attenuation=np.exp(-eps*V0*omega**2/12.)
        rr=(mag-radius_noise*corr[:,None,:])/attenuation[:,None,:]**radius_blur
        rr=np.clip(rr,.25,2.4)
    else:raise ValueError('Unknown radius pilot.')
    # Estimate the angular residual in phase units rather than displacement.
    obs=np.empty((n,K,4))
    obs[:,:,::2]=aligned.real
    obs[:,:,1::2]=angle+aligned.imag/rr
    return dict(obs=obs,r=rr,phase=angle,df=df,z=z,average=r,w=w,sensor=sig2[:,:,0])

@lru_cache(None)
def carrier(m):
    h,clock=interval(m)
    osc=np.arange(S)[None,:]*np.array([1.,m])[:,None]*(2.*pi/S)
    q=quadrature(m)
    coef=q[:,0]+1j*q[:,1]
    return np.ascontiguousarray(np.stack([h,impulse(m),clock[:,:,0],clock[:,:,1],
                np.exp(1j*osc),coef]))

@njit
def _geometry(radius,angle,df,carrier,m,eps,within,response,amp,bias):
    # For each period return HH, (B-H)(B-H)^T and (B-H)H^T. The thermal
    # source uses the diagonal two channels. The two clock columns are
    # added only in the shared hypothesis when building the covariance.
    n,K=radius.shape[:2]
    moments=np.zeros((n,K,3,4,4,2))
    # H drift rates as linear coefficients for damping, thermal intensity,
    # base clock speed squared, and measurement variance.
    drv=np.zeros((n,K,4,4))
    # H_theta, B_theta, H_detuning, B_detuning in physical step units.
    moves=np.zeros((n,K,4,4))
    Z=np.zeros((2,2,4,S))
    pos=np.empty(2,np.complex128)
    force=np.zeros(2,np.complex128)
    for i in range(n):
        for k in range(K):
            for l in range(2):
                r=radius[i,k,l];phi=angle[i,k,l]
                pos[l]=r*complex(cos(phi),sin(phi))
            # Resonant time-averaged physical parameter response.
            r1=radius[i,k,0];r2=radius[i,k,1]
            phi=angle[i,k,1]-m*angle[i,k,0]
            fac=amp*eps*2.**(-.5*(m+1))
            force[0]=fac*m*r1**(m-1)*r2*complex(-sin(phi),cos(phi))
            force[1]=fac*r1**m*complex(sin(phi),cos(phi))
            for l in range(2):
                j=2*l;speed=1. if l==0 else float(m)
                r=radius[i,k,l]
                moves[i,k,1,j]=force[l].real
                moves[i,k,1,j+1]=force[l].imag/r
                moves[i,k,0,j]=.5*force[l].real
                moves[i,k,0,j+1]=.5*force[l].imag/r
                drv[i,k,j,0]=-.5*eps*r
                drv[i,k,j,1]=.25*eps/r
                drv[i,k,j,3]=.5*df[i,l]/r*bias
                if l==1:
                    moves[i,k,2,j+1]=.5*eps
                    moves[i,k,3,j+1]=eps
            if not within:
                for l in range(2):
                    j=2*l;r=radius[i,k,l]
                    for q in range(3):
                        a=eps/(6. if q==2 else 3.)
                        moments[i,k,q,j,j,0]=a
                        moments[i,k,q,j+1,j+1,0]=a/(r*r)
                        for p in range(2):
                            moments[i,k,q,j+1,2*p+1,1]=a*(1. if l==0 else m)*(1. if p==0 else m)
                continue
            # Nominal oscillator impulse responses before this period is
            # demodulated, expressed in radius and phase coordinates.
            for l in range(2):
                r=radius[i,k,l];j=2*l
                e=pos[l].conjugate()/r
                speed=1. if l==0 else float(m)
                hd=0j;hc=0j;hdet=0j;ht=0j;bt=0j
                for s in range(S):
                    a=carrier[0,l,s]*e
                    b=carrier[1,l,s]*e
                    c=(pos[l].real*carrier[2,l,s]+pos[l].imag*carrier[3,l,s])*e
                    u=1j*r/sqrt(S)
                    Z[0,0,j,s]=a.real;Z[0,0,j+1,s]=a.imag/r
                    Z[0,1,j,s]=(b-a).real;Z[0,1,j+1,s]=(b-a).imag/r
                    Z[1,0,j,s]=speed*c.real;Z[1,0,j+1,s]=speed*c.imag/r
                    Z[1,1,j,s]=speed*(u-c).real;Z[1,1,j+1,s]=speed*(u-c).imag/r
                    rot=pos[l]*carrier[4,l,s]
                    q=sqrt(2.)*rot.real
                    p=-sqrt(2.)*rot.imag
                    hd-=eps/sqrt(S)*p*a
                    hc-=.5*eps*(s/S)*speed*speed*carrier[5,l,s]*q*e
                    if l==1:hdet+=eps/sqrt(S)*c
                    if response:
                        vals=derivatives(sqrt(2.)*(pos[0]*carrier[4,0,s]).real,
                                         sqrt(2.)*(pos[1]*carrier[4,1,s]).real,m)
                        kick=-amp*eps/(2.*sqrt(S))*vals[l]*(.5 if k==0 and s==0 else 1.)
                        ht+=kick*a;bt+=kick*b
                if response:
                    moves[i,k,0,j]=ht.real;moves[i,k,0,j+1]=ht.imag/r
                    moves[i,k,1,j]=bt.real;moves[i,k,1,j+1]=bt.imag/r
                drv[i,k,j,0]=hd.real;drv[i,k,j+1,0]=hd.imag/r
                drv[i,k,j,2]=hc.real;drv[i,k,j+1,2]=hc.imag/r
                if l==1:
                    moves[i,k,2,j]=hdet.real;moves[i,k,2,j+1]=hdet.imag/r
            for a in range(4):
                for b in range(4):
                    for source in range(2):
                        if source==0 and a//2!=b//2:continue
                        hh=0.;uu=0.;uh=0.
                        for s in range(S):
                            h1=Z[source,0,a,s];h2=Z[source,0,b,s]
                            u1=Z[source,1,a,s];u2=Z[source,1,b,s]
                            hh+=h1*h2;uu+=u1*u2;uh+=u1*h2
                        moments[i,k,0,a,b,source]=eps*hh
                        moments[i,k,1,a,b,source]=eps*uu
                        moments[i,k,2,a,b,source]=eps*uh
            for l in range(2):
                j=2*l;r=radius[i,k,l]
                # Ito curvature of r and phase of the integrated readout.
                drv[i,k,j,1]=0.
                for source in range(2):
                    drv[i,k,j,source+1]+=.5*r*moments[i,k,0,j+1,j+1,source]
                    drv[i,k,j+1,source+1]-=moments[i,k,0,j,j+1,source]/r
    return moments,drv,moves

def geometry(pilot,m,tau,*,within=True,response=True,amp=AMP,bias=1.):
    n,K=pilot['r'].shape[:2]
    return _geometry(pilot['r'],pilot['phase'],pilot['df'],carrier(m),m,tau/K,
                     within,response,amp,bias)

def candidates(pilot,m,thermal=1,sensor=3,adaptive=True):
    return slots(pilot['z'],pilot['average'],pilot['w'],m,thermal,sensor,adaptive)
