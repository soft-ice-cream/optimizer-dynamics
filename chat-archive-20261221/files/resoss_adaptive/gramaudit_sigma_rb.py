"""Conditional reflection of the two latent sensor precisions.

The input energy is calculated ONCE from the actual scaled complex errors.
Each channel has K complex observations, or 2K independent real components.
The prior on each sensor STANDARD DEVIATION is uniform on [.018,.16].
Repeated signs in a physical pair share the same measurement error.
"""
from common import np
from scipy.special import gammainc,gammaincc,gammaincinv,gammainccinv
from gramaudit_sigma import LO,HI


def sensor_energy(d):
    return d[6]**2*np.sum(d[9]**2,axis=(1,3))


def _gamma_parts(sigma,energy,K):
    sigma,energy=np.broadcast_arrays(np.asarray(sigma,float),np.asarray(energy,float))
    if not np.isfinite(sigma).all() or np.any((sigma<LO)|(sigma>HI)):
        raise ValueError('Sensor standard deviation outside prior')
    if not np.isfinite(energy).all() or np.any(energy<=0.) or K<1:
        raise ValueError('Require positive finite energy and period count')
    a=K-.5
    lo=.5*energy/HI**2
    hi=.5*energy/LO**2
    y=.5*energy/sigma**2
    p=gammainc(a,y)
    q=gammaincc(a,y)
    pl=gammainc(a,lo)
    qh=gammaincc(a,hi)
    # Select small-tail differences to avoid subtracting nearly equal ones.
    left=np.where(y<=a,p-pl,gammaincc(a,lo)-q)
    right=np.where(y>=a,q-qh,gammainc(a,hi)-p)
    left=np.maximum(left,0.)
    right=np.maximum(right,0.)
    z=left+right
    if np.any(z<1.e-275) or not np.isfinite(z).all():
        raise FloatingPointError('Truncated Gamma mass too small for double precision')
    return a,lo,hi,y,pl,qh,left,right


def precision_rank(sigma,energy,K):
    """Conditional probability of precision <= its sampled value."""
    a,lo,hi,y,pl,qh,left,right=_gamma_parts(sigma,energy,K)
    return left/(left+right)


def _decode(energy,a,lo,hi,p,q):
    y=np.where(p<q,gammaincinv(a,np.minimum(p,.5)),
               gammainccinv(a,np.minimum(q,.5)))
    y=np.clip(y,lo,hi)
    if not np.isfinite(y).all():raise FloatingPointError('Nonfinite Gamma quantile')
    return np.clip(np.sqrt(.5*np.asarray(energy)/y),LO,HI)


def precision_quantile(u,energy,K):
    """Return sensor *standard deviation* at conditional precision rank u."""
    u,energy=np.broadcast_arrays(np.asarray(u,float),np.asarray(energy,float))
    if not np.isfinite(u).all() or np.any((u<0.)|(u>1.)):
        raise ValueError('Rank outside [0,1]')
    sigma=np.full_like(energy,.5*(LO+HI))
    a,lo,hi,y,pl,qh,left,right=_gamma_parts(sigma,energy,K)
    z=left+right
    return _decode(energy,a,lo,hi,pl+u*z,qh+(1.-u)*z)


def reflected_sigma(sigma,energy,K):
    """The single joint antithetic candidate, using both conditional ranks."""
    a,lo,hi,y,pl,qh,left,right=_gamma_parts(sigma,energy,K)
    return _decode(energy,a,lo,hi,pl+right,qh+left)


def posterior_variance(energy,K):
    """Exact E[sigma**2 | scaled errors]. Each input is a sum of K moduli squared."""
    energy=np.asarray(energy,dtype=float)
    if K<2 or not np.isfinite(energy).all() or np.any(energy<=0.):
        raise ValueError('Require K >= 2 and positive finite energy')
    lo=.5*energy/HI**2
    hi=.5*energy/LO**2
    def mass(a):
        return np.where(lo>=a,gammaincc(a,lo)-gammaincc(a,hi),
                        gammainc(a,hi)-gammainc(a,lo))
    d=mass(K-.5)
    if np.any(d<1.e-275):
        raise FloatingPointError('Truncated Gamma mass too small for double precision')
    y=(.5*energy/(K-1.5))*(mass(K-1.5)/d)
    if (not np.isfinite(y).all() or np.any(y<LO**2*(1.-1.e-9))
            or np.any(y>HI**2*(1.+1.e-9))):
        raise FloatingPointError('Conditional variance outside support')
    return np.clip(y,LO**2,HI**2)


def candidate_weights(energy,K,points,prior=None):
    """Conditional law given all scaled errors and a prior-based chart.

    Use only for charts independent of the sensor innovations. For the
    reflected pair the conditional weights are exactly 1/2 by construction.
    """
    energy=np.asarray(energy,float)
    sigma=np.asarray(points,float)
    l=-2.*K*np.sum(np.log(sigma),axis=-1)-.5*np.sum(energy[:,None,:]/sigma**2,axis=-1)
    if prior is not None:l+=np.log(prior)
    l-=np.max(l,axis=1,keepdims=True)
    w=np.exp(l)
    return w/w.sum(axis=1,keepdims=True)


def calibrate(d,seed,temp=2,speed=3,clock=2,scheme='sphere',energy=None):
    """Drop-in known-nuisance pair means for a slowpair data dictionary.

    d['sensor_energy'] must be stored before discarding raw simulation draws,
    or provided directly via energy. The result is a (batch,2) array of
    normalized t means before division by b. Both labels are averaged with
    the same reflected sigma, using identical t and nuisance charts.
    """
    from slowpair import mix,orbit,sphere,conditional_values,AMP
    x,z,s,t=[d[k]for k in ('x','proxy','V','t')]
    m=int(d['m'])
    la=float(d['la'])
    K=z.shape[1]
    if energy is None:energy=d['sensor_energy']
    alt=reflected_sigma(np.sqrt(s),energy,K)**2
    nodes=orbit(d['D'],d['v'],d['shared'],temp,speed,clock)
    candidates=sphere(t,np.random.default_rng(seed),scheme)
    obs,w,trend,b,r,R=mix.frame(z,m,la/K,x=x)
    def branch(s2):
        e=mix.evidence(obs,w,trend,R,r,s2,nodes)
        return np.column_stack(conditional_values(e,t,candidates,AMP*b))
    return .5*(branch(s)+branch(alt))
