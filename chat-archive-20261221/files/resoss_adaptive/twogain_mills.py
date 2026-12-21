"""A conditional truncated-radial Stein kernel for hidden initial conditions.

The law that selects the coefficient need not be the true smoother, but it
must not read the initial condition at fixed observation and nuisance.
"""
from common import *
from scipy.special import ndtr,erfcx
from duoinit_core import LO,HI,contract
from period_shift import mask
from duo_obs import basis
from posterior_gate import AMP
ROOT2PI=np.sqrt(2.*np.pi)
def mills(x):
    return np.sqrt(.5*np.pi)*erfcx(x/np.sqrt(2.))
def boundary(a,b):
    """Return standard-normal density ratios at the two truncation points."""
    if np.any(a>=b):raise ArithmeticError('bad boundary')
    l=a>=0.;r=b<=0.;mid=~(l|r)
    x=np.empty_like(a);y=np.empty_like(b)
    if l.any():
        A=mills(a[l]);B=mills(b[l])
        w=np.exp(.5*(a[l]-b[l])*(b[l]+a[l]))
        x[l]=1./(A-B*w);y[l]=w*x[l]
    if r.any():
        A=mills(-a[r]);B=mills(-b[r])
        w=np.exp(.5*(b[r]-a[r])*(a[r]+b[r]))
        y[r]=1./(B-A*w);x[r]=w*y[r]
    if mid.any():
        z=(ndtr(b[mid])-ndtr(a[mid]))*ROOT2PI
        x[mid]=np.exp(-.5*a[mid]**2)/z
        y[mid]=np.exp(-.5*b[mid]**2)/z
    return x,y
def flux(r,mu,s,lo=LO,hi=HI,flat=False):
    if np.any(s<=0.) or np.min(r)<lo-1.e-9 or np.max(r)>hi+1.e-9:
        raise ValueError('annulus support')
    a=(lo-mu)/s;b=(hi-mu)/s;z=(r-mu)/s
    A,B=boundary(a,b)
    mid=A-B
    center=mid if flat else (lo*A-hi*B+s)/(mu+s*mid)
    # Evaluate from the nearer Gaussian tail to avoid division by small pdf.
    left=z<0.
    v=np.where(left,-a,b)
    h=np.abs(z)
    w=np.exp(.5*(h-v)*(h+v))
    Z=mills(h)-w*mills(v)
    sign=np.where(left,1.,-1.)
    if flat:
        resid=sign*center*Z-w
    else:
        F=mu*Z+sign*s*(w-1.)
        resid=(sign*(center*F-s*Z)-np.where(left,lo,hi)*w)/r
    k=1.+resid
    div=(z*resid+center)/s
    if flat:div=div+k/r
    if not np.isfinite([k,div]).all():raise ArithmeticError('Truncated Gaussian moments failed')
    return k,div,center
def estimates(d,m,y,tau=.72,scale=1.,moving=False,noise=True):
    """First observation innovation conditioned on all later differences."""
    n,K=y.shape[:2];T=K-1
    if K<2 or m not in (1,2,3)or tau<=0.:raise ValueError('bad design')
    F,G,det,nu,sig=d[2:7]
    pair=mask(d)
    eps=tau/K
    H=F*G
    r,da,rm,fr,ft=basis(y,m,tau)
    phi=y[:,0]/np.maximum(abs(y[:,0]),1.e-12)
    r0=np.maximum(r[:,:,0],.2)
    z=phi[:,1]*phi[:,0].conj()**m
    amp=2.**(-.5*(m+1))*np.column_stack([m*r0[:,0]**(m-1)*r0[:,1],r0[:,0]**m])
    a0=amp*z.imag[:,None]*np.array([[-1.,1.]])
    b0=amp*z.real[:,None]
    if moving:
        # Under a shared clock, unwrap the relative phase rather than the second carrier.
        rel=np.angle(np.exp(1j*(da[:,1]-m*da[:,0])))
        th=np.angle(y[:,:-1,1]*y[:,:-1,0].conj()**m)
        w=th+.5*rel
        mag=np.hypot(fr,ft)
        fr[pair]=np.array([[[-1.],[1.]]])*mag[pair]*np.sin(w[pair,None,:])
        ft[pair]=mag[pair]*np.cos(w[pair,None,:])
    I=np.eye(T)
    off=np.eye(T,k=1)+np.eye(T,k=-1)
    W=eps*(I*2./3.+off/6.)
    Q=H[:,:,None,None]*W+sig[:,:,None,None]**2*(2.*I-off)
    D=eps*fr
    shift=eps*(G[:,:,None]*rm-.5*H[:,:,None]/rm)
    obs=np.diff(r,axis=-1)+shift
    cov=H*eps/6.-sig**2
    q=np.zeros_like(D)
    q[:,:,0]=cov
    weights=np.linalg.solve(Q,q[...,None])[...,0]
    slope=.5*eps*a0-(weights*D).sum(2)
    intercept=r[:,:,0]+.5*eps*(G*r0-.5*H/r0)-(weights*obs).sum(2)
    variance=sig**2+eps*H/3.-cov*weights[:,:,0]
    if np.min(variance)<=0.:raise ArithmeticError('Schur complement')
    if noise:
        R=nu[:,:,None]*rm
        U=Q+R[:,:,:,None]*W*R[:,:,None,:]
        B=pair[:,None,None]*R[:,0,:,None]*W*R[:,1,None,:]
        T_cov=np.concatenate([np.concatenate([U[:,0],B],-1),np.concatenate([B.swapaxes(-1,-2),U[:,1]],-1)],-2)
        design=(eps*ft[:,:,:,None]*np.eye(2)[None,:,None,:]).reshape(n,2*T,2)
        sol=np.linalg.solve(T_cov,design).reshape(n,2,T,2)[:,:,0]
        rnu=r0*nu
        cross=rnu[:,:,None]*R[:,None,:,0]*(np.eye(2)[None]+pair[:,None,None]*(1.-np.eye(2)[None]))
        q0=cov[:,:,None]*np.eye(2)[None]+eps*cross/6.
        angular=.5*eps*b0[:,:,None]*np.eye(2)[None]-q0@sol
    else:angular=.5*eps*b0[:,:,None]*np.eye(2)[None]
    angular=angular/r0[:,:,None]
    return dict(velocity=slope,intercept=intercept,sigma=scale*np.sqrt(variance),tangent=angular)
def field(x,t,est,flat=False):
    r=abs(x)
    mu=est['intercept']-t*est['velocity']
    k,div,_=flux(r,mu,est['sigma'],flat=flat)
    v=est['velocity']
    # Constant in the polar angle, so the angular component has zero divergence.
    vr=(x/r*k*v)[:,:,None]*np.eye(2)[None]
    vt=1j*x[:,:,None]*est['tangent']
    return vr,vt,div*v
def corrections(d,m,t,y,score,tau=.72,scale=1.,moving=True,flat=False,details=False):
    x=(d[0]-1j*d[1])/np.sqrt(2.)
    est=estimates(d,m,y,tau,scale,moving)
    vr,vt,D=field(x,t,est,flat)
    first=contract(score,vr,D)
    second=contract(score,vt,np.zeros_like(D))
    if details:return dict(rad=first,ang=second,div=D,vr=vr,vt=vt,**est)
    return first+second

def tilt(law,est):
    # Taylor expansion at theta=0; used only to choose the Stein coefficients.
    mu=est['intercept'];s=est['sigma']
    a=(LO-mu)/s;b=(HI-mu)/s
    A,B=boundary(a,b)
    norm=mu+s*(A-B)
    mid=(LO*A-HI*B+s)/norm
    vv=1.+(LO*a*A-HI*b*B+s*(A-B))/norm-mid**2
    gain=est['velocity']/s
    change=gain**2*np.clip(1.-vv,0.,1.)
    return dict(s=law['s']-gain*mid,H=law['H']+change[:,:,None]*np.eye(2))
