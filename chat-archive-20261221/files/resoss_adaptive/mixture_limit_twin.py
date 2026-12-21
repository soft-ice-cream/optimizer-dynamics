"""Sensor posterior pairing without changing the physical path.

A fresh sensor scale and the correspondingly transformed innovation
produce a conditional iid copy with the same measurement. This gives a
direct, simulator-specific subvariance diagnostic.
"""
from common import np
from scipy.special import gammainc,gammaincc,gammaincinv,gammainccinv
from mixture_limit_precision import L,H,expected,bounded_control

def quantile(errsum,K,t):
    """Truncated precision posterior quantiles for independent channels."""
    r=.5*np.asarray(errsum,dtype=float)
    v=np.broadcast_to(t,r.shape)
    if (K<2 or not np.isfinite(v+r).all() or np.min(r)<0.
           or np.min(v)<0. or np.max(v)>1.):
        raise ValueError('Invalid residual, period count or quantile.')
    a=K-.5
    src=r.shape
    r=r.reshape(-1);v=v.reshape(-1)
    out=np.empty_like(r)
    zero=r==0.
    out[zero]=H*((L/H)**a*(1.-v[zero])+v[zero])**(1./a)
    for upper,prob,inv in ((False,gammainc,gammaincinv),(True,gammaincc,gammainccinv)):
        use=((r*L>a)==upper)&~zero
        if not use.any():continue
        b=r[use];u=v[use]
        p=prob(a,L*b)*(1.-u)+prob(a,H*b)*u
        out[use]=inv(a,p)/b
    out[v==0.]=L;out[v==1.]=H
    bad=(~np.isfinite(out))|(out<L)|(out>H)
    if bad.any():
        import mpmath as mp
        with mp.workdps(80):
            for j in np.flatnonzero(bad):
                b=mp.mpf(float(r[j]))
                q=mp.mpf(float(v[j]))
                left=mp.mpf(L);right=mp.mpf(H)
                if b*L>a:
                    cdf=lambda x:-mp.gammainc(a,b*x,mp.inf)
                else:
                    cdf=lambda x:mp.gammainc(a,0,b*x)
                c=(1-q)*cdf(left)+q*cdf(right)
                for _ in range(80):
                    x=(left+right)/2
                    if cdf(x)<c:left=x
                    else:right=x
                out[j]=float((left+right)/2)
    if not np.isfinite(out).all() or np.min(out)<L or np.max(out)>H:
        raise ArithmeticError('Failed to sample precision.')
    return out.reshape(src)

def redraw(data,seed):
    """Preserve all innovations except the scales/innovations of the sensor."""
    sig=data[6]
    e2=(data[9]**2).sum((1,3))*(sig**2)
    v=np.random.default_rng(seed).random(sig.shape)
    t=quantile(e2,data[9].shape[1],v)
    new=1./np.sqrt(t)
    scale=(sig/new)[:,None,:,None]
    return data[:6]+(new,)+data[7:9]+(data[9]*scale,)

def labels(data,m,theta,tau,*,seed):
    """Origin label, an iid conditional twin, and their control versions.

    The twin uses an independent seed and requires a second label evaluation.
    All six labels have the same expectation conditional on measurement
    and parameter. The two labels share their physical simulation.
    """
    import origin_project as op
    alt=redraw(data,seed)
    y,o=op.labels(data,m,theta,tau)
    yy,u=op.labels(alt,m,theta,tau)
    if np.max(abs(yy-y))>1.e-10:
        raise ArithmeticError('The physical measurement changed.')
    a=o['origin'];b=u['origin']
    v=bounded_control(data,y,m,theta,tau,details=True)
    w=bounded_control(alt,y,m,theta,tau,details=True)
    x=a+v['raw'];z=b+w['raw']
    return y,dict(origin=a,twin=b,average=.5*(a+b),sensor=x,sensor_twin=z,
                  sensor_average=.5*(x+z),capped=a+v['delta'],capped_twin=b+w['delta'],
                  ratio=v['ratio'],ratio_twin=w['ratio'],measurement_error=np.max(abs(yy-y)),
                  precision=1./data[6]**2,precision_twin=1./alt[6]**2)
