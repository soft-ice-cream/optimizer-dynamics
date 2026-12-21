"""Two physical calls and four posterior nodes for a skew Beta prior.

Coordinates x in [0,1], t=2*x-1. All weights are positive conditional
probabilities. Each call is deterministic given the prior anchor, with no
extra random numbers and no numerical integration in the sample loop.
"""
from common import np


def parameters(alpha,beta):
    if not np.isfinite([alpha,beta]).all()or min(alpha,beta)<=0.:
        raise ValueError('Positive finite shape parameters required')
    s=alpha+beta
    mu=alpha/s
    v=mu*(1.-mu)/(s+1.)
    return mu,v


def _radii(r,mu):
    """Distances from the mean to the two endpoints, logit gap r."""
    r=np.asarray(r,float)
    z=np.maximum(r,1.e-18)
    den=-np.expm1(-z)
    x=-np.expm1(-mu*z)/den*np.exp(-(1.-mu)*z)
    y=-np.expm1(-mu*z)/den
    d=mu*(1.-mu)
    u=.5*d*r*(1.-d*r*r/12.)
    h=d*(1.-2.*mu)*r*r/12.
    return np.where(r<1.e-4,u-h,mu-x),np.where(r<1.e-4,u+h,y-mu)


def _inverse(x,mu):
    """Invert one monotone physical branch via bisection."""
    lower=(x<mu)
    target=np.abs(x-mu)
    high=np.where(lower,-np.log(x)/(1.-mu),-np.log1p(-x)/mu)
    low=np.zeros_like(high)
    for _ in range(60):
        mid=.5*(low+high)
        a,b=_radii(mid,mu)
        use=np.where(lower,a,b)<target
        low=np.where(use,mid,low)
        high=np.where(use,high,mid)
    return .5*(low+high)


def _second(r,alpha,beta,mu,v):
    """Find the other radius with identical integrated variance deficit.

    Use a log divided difference so the spurious root at r is removed.
    """
    def logD(r):
        log=lambda w:np.log(-np.expm1(-w*r))
        return ((alpha+1.)*log(mu)+(beta+1.)*log(1.-mu)
                -(alpha+beta+1.)*log(1.)-alpha*(1.-mu)*r)
    high=-logD(r)/(alpha*(1.-mu))
    low=np.zeros_like(r)
    a,b=_radii(r,mu)
    for _ in range(60):
        mid=.5*(low+high)
        left=np.minimum(mid,r)
        delta=abs(mid-r)
        def diff(w):
            return np.log1p(-np.expm1(-w*delta)/np.expm1(np.minimum(w*left,700.)))
        val=((alpha+1.)*diff(mu)+(beta+1.)*diff(1.-mu)
             -(alpha+beta+1.)*diff(1.)-alpha*(1.-mu)*delta)
        use=np.where(delta==0.,a*b<v,val>0.)
        low=np.where(use,mid,low)
        high=np.where(use,high,mid)
    return .5*(low+high)


def _physical(r,mu):
    a,b=_radii(r,mu)
    den=a+b
    p=np.divide(b,den,out=np.full_like(b,.5),where=den>0.)
    x=np.column_stack([np.clip(mu-a,0.,mu),np.clip(mu+b,mu,1.)])
    return x,np.column_stack([p,1.-p]),a*b


def beta_chart(t,alpha,beta):
    """Return physical nodes, physical masses, posterior nodes, posterior masses.

    The two physical calls correspond to the first-level pair of the
    input anchor. Four posterior nodes are sorted in increasing order.
    The prior is t=2X-1 with X~Beta(alpha,beta).
    """
    mu,v=parameters(alpha,beta)
    t=np.asarray(t,float).reshape(-1)
    if not np.isfinite(t).all()or np.any(abs(t)>1.):
        raise ValueError('Expected t in [-1,1]')
    x=.5*(1.+t)
    endpoint=(x==0.)|(x==1.)
    center=abs(x-mu)<=2.e-16
    r=_inverse(np.where(endpoint|center,.5*mu,x),mu)
    q=_second(r,alpha,beta,mu,v)
    large=800./min(mu,1.-mu)
    r=np.where(endpoint,large,np.where(center,0.,r))
    q=np.where(endpoint,0.,np.where(center,large,q))
    physical,p,_=_physical(r,mu)
    lo,lp,lv=_physical(np.minimum(r,q),mu)
    hi,hp,hv=_physical(np.maximum(r,q),mu)
    w=np.divide(hv-v,hv-lv,out=np.full_like(hv,.5),where=hv-lv>1.e-13)
    w=np.clip(w,0.,1.)[:,None]
    nodes=np.column_stack([hi[:,0],lo,hi[:,1]])
    prob=np.column_stack([(1.-w)*hp[:,:1],w*lp,(1.-w)*hp[:,1:]])
    return 2.*physical-1.,p,2.*nodes-1.,prob


def normalized(e,physical,nodes,prob,scale,center=0.,latent=None):
    """E[t-center | branch observations, chart] for a paired physical solve.

    e stores (common-path log likelihood, drift score, information) as
    (batch, latent, 3). Both physical nodes share the zero-signal noise.
    Only the conditional first moment equal to center is used for stability.
    """
    ll,h,j=np.moveaxis(e,-1,0)
    if latent is not None:ll=ll+np.log(latent)
    nodes=nodes[:,None,:]
    p=prob[:,None,:]
    out=[]
    for t in physical.T:
        delta=scale*(nodes-t[:,None,None])
        shift=delta*(h[:,:,None]-.5*j[:,:,None]*delta)
        log=ll[:,:,None]+shift
        mode=log.max(axis=(1,2),keepdims=True)
        w=p*np.exp(log-mode)
        num=np.sum((nodes-center)*w,axis=(1,2))
        den=w.sum(axis=(1,2))
        tiny=np.max(abs(shift),axis=(1,2))<.5
        if np.any(tiny):
            r=p[tiny]*np.exp(ll[tiny,:,None]-mode[tiny])
            num[tiny]=np.sum((nodes[tiny]-center)*r*np.expm1(shift[tiny]),axis=(1,2))
        out.append(num/den)
    return np.column_stack(out)

def mirror_chart(t,alpha,beta):
    """Couple the first-level radius by opposite CDF ranks with equal weights.

    This is the optimum second pair among couplings with equal half masses
    for minimizing the variance of the two conditional variances.
    """
    from scipy.special import betainc,betaincc
    mu,v=parameters(alpha,beta)
    t=np.asarray(t,float).reshape(-1)
    if not np.isfinite(t).all()or np.any(abs(t)>1.):
        raise ValueError('Expected t in [-1,1]')
    x=.5*(1.+t)
    endpoint=(x==0.)|(x==1.)
    center=abs(x-mu)<=2.e-16
    very_large=800./min(mu,1.-mu)
    r=_inverse(np.where(endpoint|center,.5*mu,x),mu)
    r=np.where(endpoint,very_large,np.where(center,0.,r))
    def tails(y):
        low=np.clip(y[:,0],0.,1.)
        high=np.clip(y[:,1],0.,1.)
        middle=betainc(alpha,beta,high)-betainc(alpha,beta,low)
        outside=betainc(alpha,beta,low)+betaincc(alpha,beta,high)
        return middle,outside
    x,p,_=_physical(r,mu)
    a,b=tails(x)
    low=np.zeros(len(x))
    high=np.full(len(x),very_large)
    for _ in range(65):
        mid=.5*(low+high)
        y,_p,_v=_physical(mid,mu)
        c,d=tails(y)
        use=np.where(a<.5,d>a,c<b)
        low=np.where(use,mid,low)
        high=np.where(use,high,mid)
    y,q,_=_physical(.5*(low+high),mu)
    return 2.*x-1.,p,2.*np.column_stack([x,y])-1.,.5*np.column_stack([p,q])


def iid_chart(t,other,alpha,beta):
    """The extra first-level pair comes from an independent prior draw."""
    mu,_=parameters(alpha,beta)
    a=np.asarray(t,float).reshape(-1)
    b=np.asarray(other,float).reshape(-1)
    u=.5*(np.concatenate([a,b])+1.)
    if len(a)!=len(b)or not np.isfinite(u).all()or np.any((u<0.)|(u>1.)):
        raise ValueError('Expected equally sized t, other in [-1,1]')
    endpoint=(u==0.)|(u==1.)
    center=abs(u-mu)<=2.e-16
    r=_inverse(np.where(endpoint|center,.5*mu,u),mu)
    r=np.where(endpoint,800./min(mu,1.-mu),np.where(center,0.,r))
    x,p,_=_physical(r,mu)
    u,v=np.split(2.*x-1.,2)
    p,q=np.split(p,2)
    return u,p,np.column_stack([u,v]),.5*np.column_stack([p,q])
