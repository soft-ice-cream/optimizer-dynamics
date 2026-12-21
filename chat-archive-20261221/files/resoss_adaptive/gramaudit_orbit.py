"""Positive conditional t candidates containing the true prior draw.

Uniform N-point charts integrate polynomials through degree N-1 using
Young and Hamideh's Jacobi root power sums (SIAM JMA 1982). Differentiating
the roots gives conditional probabilities, not equal weights. No RNG is
used to choose the candidate chart. Fast formulas for N=3,4,6 are provided.
"""
from common import np
from functools import lru_cache


def _array(t):
    x=np.asarray(t,dtype=np.float64).reshape(-1)
    if np.any(abs(x)>1.) or not np.isfinite(x).all():
        raise ValueError('t outside [-1,1]')
    return x


def _symmetric(a,b,p):
    x=np.column_stack([-b,-a,a,b])
    y=.5*np.column_stack([1.-p,p,p,1.-p])
    return x,y


def three(t):
    t=_array(t)
    q=np.where(abs(t)<=1./3.,-3.*t,
               2.*t-np.sign(t)*np.sqrt(3.-2.*t*t))
    d=np.sqrt((9.-q*q)/18.)
    a=q/3.
    r=q/(18.*d)
    return np.column_stack([a-d,-a,a+d]),np.column_stack([1./3.+r,np.full_like(r,1./3.),1./3.-r])


def four(t):
    x=abs(_array(t))
    y=2.*(1.-x*x)/(np.sqrt(4.-3.*x*x)+x)
    a=np.minimum(x,y)
    b=np.maximum(x,y)
    p=(a+2.*b)/(3.*(a+b))
    return _symmetric(a,b,p)


def _depressed(p,q):
    """All three real roots, in increasing order, of u^3+p u+q=0."""
    r=np.sqrt(-p/3.)
    v=np.arccos(np.clip(-.5*q/r**3,-1.,1.))/3.
    return 2.*r[:,None]*np.cos(v[:,None]+(2.*np.pi/3.)*np.array([1.,2.,0.]))


def six(t):
    r=abs(_array(t))
    low=1./np.sqrt(5.)
    high=np.sqrt(3./5.)
    x=np.where((r>=low)&(r<high),-r,r)
    q=_depressed(3.*x*x-4.,x*(1.-x*x))+2.*x[:,None]
    h=np.where(r<low,q[:,1],np.where(r<high,q[:,2],q[:,0]))
    h=np.clip(h,0.,1.)[:,None]
    v=h[:,0]
    y=_depressed((v*v-9.)/15.,v*(9.-v*v)/135.)+h/3.
    w=(15.*y*y-12.*h*y+3.*h*h-4.)/(45.*y*y-30.*h*y+6.*h*h-9.)
    nodes=np.column_stack([-y,y])
    prob=.5*np.column_stack([w,w])
    j=np.argsort(nodes,axis=1)
    return np.take_along_axis(nodes,j,1),np.take_along_axis(prob,j,1)


def symmetric(t,moment,deficit):
    """Four nodes for any atomless symmetric radial law with full support.

    moment = E[t^2]. deficit(r) is proportional to the integral of
    (moment-x^2) p_abs(x) between zero and r, with identical normalization
    on both sides of the maximum. The two branches must be strictly monotone.
    """
    x=abs(_array(t))
    if not 0.<moment<1.:raise ValueError(moment)
    r=np.sqrt(moment)
    low=x<r
    y=deficit(x)
    a=np.where(low,r,0.)
    b=np.where(low,1.,r)
    for j in range(55):
        c=(a+b)*.5
        increase=np.where(low,deficit(c)>y,deficit(c)<y)
        a=np.where(increase,c,a)
        b=np.where(increase,b,c)
    other=.5*(a+b)
    a=np.minimum(x,other)
    b=np.maximum(x,other)
    den=b*b-a*a
    p=np.divide(b*b-moment,den,out=np.full_like(a,.5),where=den>0.)
    return _symmetric(a,b,np.clip(p,0.,1.))


def beta(t,alpha):
    """t=2X-1, X~Beta(alpha,alpha)."""
    if alpha<=0.:raise ValueError(alpha)
    return symmetric(t,1./(2.*alpha+1.),lambda x:x*np.maximum(1.-x*x,0.)**alpha)


def triangular(t):
    return symmetric(t,1./6.,lambda x:x*(1.-x)**2*(2.+3.*x))


def _parameters(n,h,plus):
    if n<2:raise ValueError(n)
    if n%2==0:
        return (n//2,-h,h,-1.) if plus else (n//2,h,-h,1.)
    return ((n+1)//2,-h,h-1.,-1.) if plus else (n//2,h,1.-h,1.)


def _coeff(k,a,b,da):
    # Monic Jacobi recurrence at constant a+b. k=1 explicitly cancels
    # the factor 1+a+b, which vanishes for odd-rank upper branches.
    s=a+b
    if k==0:return (b-a)/(s+2.),-2.*da/(s+2.),0.,0.
    t=2.*k+s
    main=(b*b-a*a)/(t*(t+2.))
    dmain=-2.*da*s/(t*(t+2.))
    coef=4./(t*t*(t+1.)) if k==1 else 4.*k*(k+s)/(t*t*(t*t-1.))
    off=coef*(k+a)*(k+b)
    doff=coef*da*(b-a)
    return main,dmain,off,doff


def _polynomial(n,h,x,plus):
    m,a,b,da=_parameters(n,h,plus)
    P=1.
    prev=dP=dp=dhP=dhp=0.
    for k in range(m):
        u,v,c,d=_coeff(k,a,b,da)
        hnew=(x-u)*dhP-v*P-c*dhp-d*prev
        dnew=(x-u)*dP+P-c*dp
        Y=(x-u)*P-c*prev
        P,prev,dP,dp,dhP,dhp=Y,P,dnew,dP,hnew,dhP
    return P,dP,dhP


def _roots(n,h,plus):
    m,a,b,da=_parameters(n,h,plus)
    J=np.zeros((len(h),m,m))
    for k in range(m):
        main,_,off,_=_coeff(k,a,b,da)
        J[:,k,k]=main
        if k>0:J[:,k-1,k]=J[:,k,k-1]=np.sqrt(np.maximum(off,0.))
    x=np.linalg.eigvalsh(J)
    q,d,v=_polynomial(n,h[:,None],x,plus)
    return x,-v/d


def chart(n,h):
    """Map a uniform h in [0,1] to the conditional nodes and masses."""
    h=np.asarray(h,dtype=np.float64).reshape(-1)
    if not np.isfinite(h).all()or np.any((h<0.)|(h>1.)):raise ValueError('bad chart index')
    nodes=np.empty((len(h),n))
    weight=np.empty_like(nodes)
    for plus in (True,False):
        ix=slice(int(plus)^(n%2),None,2)
        x,dx=_roots(n,h,plus)
        nodes[:,ix]=x
        weight[:,ix]=dx*(.5 if plus else -.5)
    return nodes,weight


@lru_cache(None)
def _cuts(n):
    v=chart(n,np.array([0.,1.]))[0]
    low=v.min(0)
    high=v.max(0)
    if abs(high[:-1]-low[1:]).max()>1.e-11:raise ArithmeticError('gap')
    return .5*(high[:-1]+low[1:])


def uniform(t,n,generic=False):
    if not generic:
        if n==3:return three(t)
        if n==4:return four(t)
        if n==6:return six(t)
    x=_array(t)
    branch=np.searchsorted(_cuts(n),x)
    h=np.zeros_like(x)
    for plus in (True,False):
        use=(branch%2)==(int(plus)^(n%2))
        z=x[use]
        k=branch[use]//2
        m=(n+int(plus))//2
        orientation=np.where((m-1-k)%2,-1.,1.)*(1. if plus else -1.)
        left=np.zeros_like(z)
        right=np.ones_like(z)
        for j in range(55):
            mid=.5*(left+right)
            y=_polynomial(n,mid,z,plus)[0]
            take=y*orientation>0.
            left=np.where(take,mid,left)
            right=np.where(take,right,mid)
        h[use]=.5*(left+right)
    return chart(n,h)


def posterior(e,t,nodes,prob,scale,latent=None):
    """Conditional branch means on the working chart.

    e=(batch,hidden,3) stores log-likelihood at the common noise, drift
    score and nonnegative information. A negative branch uses -nodes.
    An unordered uniform hidden grid is treated as equally likely by default.
    For nonuniform auxiliary grids log masses must be supplied explicitly.
    """
    ll,h,j=e.transpose(2,0,1)
    if latent is not None:ll=ll+np.log(latent)
    x=nodes[:,None,:]
    p=prob[:,None,:]
    def branch(sign):
        q=scale*sign*(x-t[:,None,None])
        change=(h[:,:,None]-.5*j[:,:,None]*q)*q
        log=ll[:,:,None]+change
        peak=np.max(log,axis=(1,2),keepdims=True)
        w=np.exp(log-peak)*p
        den=w.sum(axis=(1,2))
        num=(w*x).sum(axis=(1,2))
        tiny=np.max(abs(change),axis=(1,2))<.5
        if np.any(tiny):
            # Every chart is centered. Cancel the zero-signal contribution
            # analytically instead of subtracting nearly equal noisy sums.
            u=np.exp(ll[tiny,:,None]-peak[tiny])*p[tiny]
            num[tiny]=np.sum(u*x[tiny]*np.expm1(change[tiny]),axis=(1,2))
        return sign*num/den
    return branch(1.),branch(-1.)
