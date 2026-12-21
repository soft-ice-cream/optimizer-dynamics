"""Information bounds obtained by independent branches of posterior updates.

Each branch uses disjoint sets of proposals. Conditional on the planted
latent it estimates P^t r, where P is the Gibbs transition that hides the
current point among n fresh proposals and resamples its posterior index.
Averaging over the index under the full bank removes unnecessary noise.
"""
from common import np
from math import exp,log,gcd
from period_core import njit
from ends_geo_bound import gain,reward,posterior

@njit
def _arms(logw,r,groups,steps,size,stride):
    batch,N=logw.shape
    out=np.zeros((batch,6))
    ids=np.empty(steps*size+1,np.int64)
    f=np.empty(len(ids))
    moments=np.empty(7)
    for i in range(batch):
        hi=np.max(logw[i]);norm=0.
        for j in range(N):norm+=exp(logw[i,j]-hi)
        for center in range(N):
            weight=exp(logw[i,center]-hi)/norm
            if weight==0.:continue
            moments[:]=0.;moments[0]=1.
            for branch in range(groups):
                ids[0]=center;f[0]=r[i,center]
                for j in range(1,len(ids)):
                    t=(center+(branch*steps*size+j)*stride)%N
                    ids[j]=t;f[j]=r[i,t]
                for step in range(steps-1,-1,-1):
                    first=1+step*size
                    peak=-np.inf
                    for j in range(first,first+size):peak=max(peak,logw[i,ids[j]])
                    if not np.isfinite(peak):continue
                    q=u=0.
                    for j in range(first,first+size):
                        w=exp(logw[i,ids[j]]-peak)
                        q+=w;u+=w*f[j]
                    ave=u/q
                    # Rao-Blackwellize over all choices of the next current point.
                    for j in range(first):
                        d=logw[i,ids[j]]-peak
                        if d>=0.:
                            a=q*exp(-d)
                            f[j]=(f[j]+a*ave)/(1.+a)
                        else:
                            a=exp(d)/q
                            f[j]=(a*f[j]+ave)/(1.+a)
                # Elementary symmetric averages of distinct branch outputs.
                for deg in range(min(6,branch+1),0,-1):
                    t=deg/(branch+1.)
                    moments[deg]=(1.-t)*moments[deg]+t*f[0]*moments[deg-1]
            for deg in range(1,7):out[i,deg-1]+=weight*moments[deg]
    return out

def moments(b,groups=2,steps=2,count=None,strides=(1,)):
    """Moments through order min(groups,6), using a cyclic permutation family."""
    logw=b['logw'][:,:count];r=b['label'][:,:count]
    n=logw.shape[1]
    if groups<2 or steps<1 or (n-1)%(groups*steps) or n<=groups*steps-1:
        raise ValueError('Expected count=1+groups*steps*size with positive size.')
    if not strides or any(gcd(a,n)!=1 for a in strides):raise ValueError('Strides must permute the bank.')
    size=(n-1)//(groups*steps)
    value=0.
    for a in strides:value=value+_arms(logw,r,groups,steps,size,a)
    return value[:,:min(groups,6)]/len(strides)

def quadratic(q,f,clip=None):
    """Majorize Bernoulli KL by the sharp uniform quadratic centered at tanh(f).

    q[:,0] and q[:,1] estimate the first and second powers of the smoothed
    sign. This can be negative on a single realization; only its expectation
    bounds the gap. No clipping of the Monte Carlo statistic is applied.
    """
    anchor=f if clip is None else np.clip(f,-clip,clip)
    t=np.tanh(anchor)
    if np.max(abs(t))>=1.:raise ValueError('Choose finite interior anchor logits.')
    a=np.logaddexp(0.,-2.*anchor)/(1.-t)**2
    b=np.logaddexp(0.,2.*anchor)/(1.+t)**2
    gap=np.maximum(a,b)*(q[:,1]-2.*q[:,0]*t+t*t)
    if clip is not None:gap+=reward(anchor,q[:,0])-reward(f,q[:,0])
    return gap

def polynomial(q):
    if q.shape[1]<2:raise ValueError('Need at least two branches.')
    if q.shape[1]>=6:return .5*q[:,1]+q[:,3]/12.+(log(2.)-7./12.)*q[:,5]
    if q.shape[1]>=4:return .5*q[:,1]+(log(2.)-.5)*q[:,3]
    return log(2.)*q[:,1]

def scores(b,f,groups=2,steps=2,count=None,strides=(1,),clip=3.):
    q=moments(b,groups,steps,count,strides)
    base=reward(f,q[:,0]);mass=b['M']
    g=quadratic(q,f,clip)
    p=polynomial(q)-base
    standard=posterior(b,count)[0]
    return dict(lower=mass*base,quadratic=mass*g,polynomial=mass*p,
                naive=mass*(gain(standard)-reward(f,standard)),
                marginal_check=mass*(q[:,0]-standard)*f)

def coefficients(f):
    """Tangency and upper curvature for Phi(u)=g(sqrt(u))."""
    x=abs(f)
    t=np.tanh(f)
    a=np.divide(f,2.*t,out=np.full_like(f,.5),where=t!=0.)
    p=np.exp(-2.*x)
    q=p/(1.+p)
    gap=4.*q*(1.-q)
    if np.min(gap)<1.e-60:raise ValueError('Use a finite interior anchor.')
    entropy=np.log1p(p)+2.*x*q
    b=(entropy-a*gap)/(gap*gap)
    return t,a,b

def hermite(q,f,clip=None,degree=4):
    """Expected KL upper at an observable anchor; no gamma or initial-state inputs."""
    if degree not in (4,6) or q.shape[1]<degree:raise ValueError('Need four or six independent groups.')
    anchor=f if clip is None else np.clip(f,-clip,clip)
    t,a,b=coefficients(anchor)
    v=t*t
    second=q[:,1]-2.*t*q[:,0]+v
    fourth=q[:,3]-2.*v*q[:,1]+v*v
    if degree==4:
        result=a*second+b*fourth
    else:
        # Secant bound for the second divided difference of Phi.
        small=v<.002
        b0=np.empty_like(t)
        b0[small]=0.
        for j in range(2,8):
            b0[small]+=(j-1.)*v[small]**(j-2)/(2.*j*(2.*j-1.))
        b0[small]+=v[small]**6/(12.*(1.-v[small]))
        b0[~small]=(a[~small]*v[~small]-gain(t[~small]))/(v[~small]**2)
        sixth=q[:,5]-2.*v*q[:,3]+v*v*q[:,1]
        result=a*second+b0*fourth+(b-b0)*sixth
    if clip is not None:result+=reward(anchor,q[:,0])-reward(f,q[:,0])
    return result

def correction(f,r,psi):
    """A lower certificate and its deployed score f+2*a*psi.

    psi must be a function of Y, fitted independently of these evaluation
    records. The guarantee holds in expectation for any unbiased label r.
    """
    t,a,_=coefficients(f)
    return a*(2.*(r-t)*psi-psi**2),f+2.*a*psi
