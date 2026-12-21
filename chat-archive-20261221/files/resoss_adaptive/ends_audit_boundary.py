"""First-order boundary integral and a Y-only response correction.

The surface calculation approximates the infinite-mode limit at c>0.
The finite predictor uses the K-dependent endpoint covariance and a pair
of tangent strips. It is diagnostic and has no exact finite unbiasedness.
"""
from common import np
from scipy.special import ndtr,log_ndtr,softmax
from scipy.integrate import quad
from math import pi,sqrt,log
import mixture_limit as mix
from ends_audit_direct import INNER,OUTER,LO,HI
from functools import lru_cache
SQRT2PI=np.sqrt(2.*np.pi)
def pdf(x):return np.exp(-.5*x*x)/SQRT2PI

@lru_cache(None)
def mills():
    return quad(lambda v:np.exp(-v*v-np.log(2.*np.pi)-log_ndtr(v)),
                -40.,40.,epsabs=1.e-13,epsrel=1.e-12,points=[0.])[0]

def radial_density(r):
    return 2.*r/(OUTER**2-INNER**2)

def radius_moment(k):
    return (OUTER**(2+2*k)-INNER**(2+2*k))/((OUTER**2-INNER**2)*(1.+k))

def closed(m):
    s1=log(HI/LO)/(HI-LO)
    s2=1./(LO*HI)
    R1=2.**(-m-1)*m*m*radius_moment(m-1)*radius_moment(1)
    R2=2.**(-m-1)*radius_moment(m)
    faces=[]
    for i in range(2):
        for r in (INNER,OUTER):
            radial=2.**(-m-2)*(m*m*r**(2*m-2)*radius_moment(1)if i==0 else radius_moment(m))
            faces.append(.25*s1*mills()*radial_density(r)*radial)
    return dict(m=m,F=s2*(R1+R2)/12.,B=sum(faces),mills=mills(),
                inner1=faces[0],outer1=faces[1],inner2=faces[2],outer2=faces[3])

def terms(r,sigma,D,v,shared,m,c,normal,phase,gridX,gridW,thermal=3,clock=5,order=64):
    """Evaluate all surface integrands at frozen radii.
    normal is a radial index 0 or 1. Opposite normal signs give the same
    integral after simultaneously negating the Gaussian sample.
    """
    n,J=gridX.shape[:2]
    a=1./(np.pi*np.arange(1,J+1))**2
    d=-2.*np.sqrt(2.)*a*(np.arange(1,J+1)%2)
    scale=r*np.array([[1.,m]])
    p=np.sqrt(c*a)
    var=sigma[:,None,:]**2+c*a[None,:,None]*D[:,None,:]
    z=gridX*np.sqrt(np.concatenate([var,var],axis=2))
    z[:,:,2:]+=p[None,:,None]*v[:,None,None]*scale[:,None,:]*gridW
    t=2.**(-.5*(m+1))*np.column_stack([m*r[:,0]**(m-1)*r[:,1],r[:,0]**m])
    R=np.column_stack([np.sin(phase)[:,None]*t*np.array([-1.,1.]),np.cos(phase)[:,None]*t])
    node,lw=mix.grid(thermal,clock)
    values=mix.evidence(z,c*a,d,R,scale,sigma**2,node)
    prob=softmax(values[:,:,0]+lw,axis=1)
    T=values[:,:,1]
    G=(T*prob).sum(1)
    # Integrate all nuisance variables except the selected radial diffusivity.
    uniq,idx=np.unique(node[:,normal],return_inverse=True)
    P=np.column_stack([prob[:,idx==j].sum(1)for j in range(len(uniq))])
    U=np.column_stack([(prob*(T-G[:,None]))[:,idx==j].sum(1) for j in range(len(uniq))])
    A=sigma[:,normal,None]
    speed=np.sqrt(c*uniq[None,:])/A
    Jt=np.maximum(speed,1.e-20)
    omega=A*np.sqrt(Jt/np.tanh(Jt))
    beta=R[:,normal,None]*np.tanh(.5*Jt)/Jt
    k=c*a[None,:,None]*uniq[None,None,:]
    g=-sqrt(2.)*(z[:,:,normal,None]*k/(A[:,None,:]**2+k)).sum(1)
    left=np.min(g-10.*omega,axis=1)
    right=np.max(g+10.*omega,axis=1)
    x,w=mix.legendre(order)
    s=left[:,None]+(right-left)[:,None]*x
    h=(s[:,:,None]-g[:,None,:])/omega[:,None,:]
    pr=ndtr(h)
    norm=(pr*P[:,None,:]).sum(2)
    dif=(pr*U[:,None,:]-pdf(h)*(P*beta/omega)[:,None,:]).sum(2)
    value=(dif*dif/np.maximum(norm,1.e-280))@w*(right-left)
    if not np.isfinite(value).all():raise ArithmeticError('Bad surface integral.')
    return value

def limit(n,m,c,seed,*,J=64,thermal=3,clock=5,order=64):
    rng=np.random.default_rng(seed)
    radius=np.sqrt(rng.uniform(.45,1.85,(n,2)))
    phase=rng.uniform(-np.pi,np.pi,n)
    sigma=rng.uniform(LO,HI,(n,2))
    D=rng.uniform(.18,.75,(n,2))*rng.uniform(.055,.22,(n,2))
    v=rng.uniform(.5,1.75,n)
    shared=rng.random(n)<.5
    z=rng.normal(size=(J,4,n)).transpose(2,0,1)
    # A separate stream for the clock preserves mode prefixes as J changes.
    w=np.random.default_rng(seed+1).normal(size=(J,2,n)).transpose(2,0,1)
    w[shared,:,1]=w[shared,:,0]
    out=[]
    for i in range(2):
        for f in (INNER,OUTER):
            r=radius.copy();r[:,i]=f
            val=terms(r,sigma,D,v,shared,m,c,i,phase,z,w,thermal,clock,order)
            out.append(radial_density(f)*val)
    return np.column_stack(out)

def finite(y,m,tau,*,thermal=3,clock=5,s2=None,J=None):
    """Normalized slope and its correction in the local tangent strips.
    Labels have been divided by b. If s2 is omitted, only Y is used.
    """
    n,K=y.shape[:2]
    z,w,d,b,scale,R=mix.frame(y,m,tau)
    r=abs(y.mean(1))
    node,lw=mix.grid(thermal,clock)
    if s2 is None:s2=mix.sensor(y)
    if J is not None:z=z[:,:J];w=w[:J];d=d[:J]
    values=mix.evidence(z,w,d,R,scale,s2,node)
    lp=values[:,:,0]+lw
    T=values[:,:,1]
    G=np.sum(softmax(lp,axis=1)*T,axis=1)
    weights=lp.copy()
    H=T.copy()
    link=-np.sqrt(2.)*w*np.cos(np.pi*np.arange(1,len(w)+1)/(2.*K))
    factor=K*tau*(1./3.+1./(2.*K)+1./(6.*K*K))
    for l in (0,1):
        uniq,idx=np.unique(node[:,l],return_inverse=True)
        var=s2[:,l,None,None]+w[None,:,None]*uniq[None,None,:]
        cross=link[None,:,None]*uniq[None,None,:]
        g=(cross/var*z[:,:,l,None]).sum(1)
        omega2=s2[:,l,None]+factor*uniq[None,:]-(cross*cross/var).sum(1)
        if np.any(omega2<=0.):raise ArithmeticError('Invalid intercept variance.')
        omega=np.sqrt(omega2)
        beta=R[:,l,None]*(.5-(cross/var*d[None,:,None]).sum(1))
        lower=(np.sqrt(K)*(r[:,l,None]-INNER)-g)/omega
        upper=(np.sqrt(K)*(OUTER-r[:,l,None])+g)/omega
        mass=np.maximum(ndtr(np.minimum(lower,upper))-ndtr(-np.maximum(lower,upper)),1.e-280)
        derivative=beta/omega*(pdf(upper)-pdf(lower))
        H+=(derivative/mass)[:,idx]
        weights+=np.log(mass)[:,idx]
    adj=np.sum(softmax(weights,axis=1)*H,axis=1)
    return G,adj

def force_near_face(data,c,K,seed,m):
    """Importance sample the physical prior near all four annular faces."""
    rng=np.random.default_rng(seed)
    x=(data[0]-1j*data[1])/sqrt(2.)
    r=abs(x)
    width=1.1*np.sqrt(data[6]**2+(c/3.)*data[2]*data[3])/sqrt(K)
    a=OUTER-INNER
    norm=-np.expm1(-a/width)
    gap=-width*np.log1p(-rng.random(r.shape)*norm)
    analytic=closed(m)
    q=np.array([analytic[tag]for tag in ('inner1','outer1','inner2','outer2')])
    q=.1+.6*q/q.sum()
    u=rng.random(len(r))
    branch=rng.choice(4,size=len(r),p=q)
    i=branch//2
    near=np.where((branch%2==0)[:,None],INNER+gap,OUTER-gap)
    original=.1
    for l in (0,1):
        use=(i==l)&(u>=original)
        r[use,l]=near[use,l]
    p=(q[::2]*np.exp((INNER-r)/width)+q[1::2]*np.exp((r-OUTER)/width))/(width*norm)
    weight=1./(original+(1.-original)*(p/radial_density(r)).sum(1))
    new=x*(r/abs(x))
    return (sqrt(2.)*new.real,-sqrt(2.)*new.imag)+data[2:],weight
