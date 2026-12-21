"""Centered moment controls at the resonant Gaussian reference density.

Only a mean-preserving pair of prior draws is simulated. The two branch
likelihoods and the likelihood at the prior mean suffice for ALL orders.
No extra input examples are passed through the neural network. Values
returned by corrected() are normalized, centered training coefficients.
They are not themselves posterior class probabilities.
"""
from common import np
from gramaudit_orbit_beta import parameters,_inverse,_physical


def beta_moments(a,c,order):
    """Central moments of T=2X-1 for X~Beta(a,c), by integration by parts."""
    mu=2.*parameters(a,c)[0]-1.
    m=np.zeros(order+1)
    m[0]=1.
    for k in range(2,order+1):
        m[k]=(k-1.)/(a+c+k-1.)*((1.-mu*mu)*m[k-2]-2.*mu*m[k-1])
    return mu,m


def first_pair(t,a,c):
    """The first-level physical pair. No second-level inversion required."""
    if a==c:
        t=abs(np.asarray(t,float).reshape(-1))
        if not np.isfinite(t).all()or np.max(t)>1.:raise ValueError('Invalid anchor')
        q=np.column_stack([-t,t])
        return q,np.full_like(q,.5)
    m=parameters(a,c)[0]
    x=.5*(1.+np.asarray(t,float).reshape(-1))
    if not np.isfinite(x).all()or np.min(x)<0. or np.max(x)>1.:
        raise ValueError('Expected physical parameter in [-1,1]')
    endpoint=(x==0.)|(x==1.)
    center=abs(x-m)<=2.e-16
    r=_inverse(np.where(endpoint|center,.5*m,x),m)
    r=np.where(endpoint,800./min(m,1.-m),np.where(center,0.,r))
    z,w,_=_physical(r,m)
    return 2.*z-1.,w


def geometry(e,t,p,mu,W,latent=None):
    """Stable pair posterior and mean-density derivatives for each observation."""
    ll,h,i=np.moveaxis(e,-1,0)
    if latent is not None:ll=ll+np.log(latent)
    if not np.isfinite(e).all()or np.min(i)<-1.e-9:
        raise ValueError('Invalid Gaussian evidence')
    x=t-mu
    if (np.max(abs(np.sum(x*p,axis=1)))>1.e-11 or np.max(abs(p.sum(1)-1.))>1.e-11 or
        np.min(p)<=0. or np.max(abs(t))>1.00000000001):
        raise ValueError('Invalid conditional branch distribution')
    if W<=0. or abs(mu)>=1.:raise ValueError('Invalid scale or mean')
    damp=.5*W*W*(1.-mu*mu)*i
    for j in (0,1):
        k=1-j
        move=W*(t[:,k]-t[:,j])[:,None]
        delta=move*(h-.5*move*i)
        peak=np.max(ll+np.maximum(0.,delta),axis=1,keepdims=True)
        u=np.exp(ll-peak)
        v=np.exp(ll+delta-peak)
        den=(p[:,j:j+1]*u+p[:,k:k+1]*v).sum(axis=1)
        # The prior conditional mean is exactly mu. Use expm1 only on
        # nonpositive arguments, avoiding a large exponential times zero.
        gap=np.where(delta>=0.,v,-u)*np.expm1(-abs(delta))
        center=(p[:,j]*x[:,j])*gap.sum(1)/den
        offset=-W*x[:,j:j+1]
        z=ll+offset*(h-.5*offset*i)-damp
        top=z.max(1,keepdims=True)
        ref=np.exp(z-top)
        total=ref.sum(1)
        frac=np.exp((top-peak).ravel())*total/den
        if np.max(frac)>1.+1.e-9:
            raise ArithmeticError('Jensen density bound failed')
        prob=ref/total[:,None]
        score=h-offset*i
        yield center,score,i,damp,prob,frac


def corrected(e,t,p,mu,m,b,A,orders=(1,2,3,4),latent=None,check=False):
    """Return one array of centered coefficients per truncation order.

    Key 0 is the ordinary two-node posterior. m[j] is the j-th central
    moment of the true prior, not of this conditional pair. e is the
    shared zero-signal observation's evidence, drift score and information.
    """
    orders=tuple(sorted(set(orders)))
    L=max(orders)
    if min(orders)<1 or len(m)<L+2:raise ValueError('Insufficient prior moments')
    if not np.isfinite(m).all()or b<=0. or A<=0.:raise ValueError('Invalid scale')
    W=b*A
    out={k:np.zeros_like(t)for k in (0,*orders)}
    extra={k:np.zeros_like(t)for k in orders}
    x=t-mu
    moments=np.stack([np.sum(p*x**k,axis=1)for k in range(L+2)],axis=1)
    changes=moments-m[None,:L+2]
    changes[:,:2]=0.
    for branch,(base,h,i,damp,prob,frac)in enumerate(geometry(e,t,p,mu,W,latent)):
        out[0][:,branch]=base/b
        H=[np.ones_like(h),h]
        for k in range(2,L+1):H.append((h*H[-1]-i*H[-2])/k)
        S=[prob]
        power=prob
        for k in range(1,L//2+1):
            power=damp*power/k
            S.append(S[-1]+power)
        cache={}
        def ratio(j,k):
            if (j,k)not in cache:cache[(j,k)]=np.sum(S[k]*H[j],axis=1)
            return cache[(j,k)]
        for l in orders:
            D=ratio(0,l//2).copy()
            N=np.zeros_like(D)
            CD=np.zeros_like(D)
            CN=np.zeros_like(D)
            for j in range(1,l+1):
                r=ratio(j,(l-j)//2)
                nx=A*W**(j-1)*r
                N+=m[j+1]*nx
                CN+=changes[:,j+1]*nx
                if j>=2:
                    dx=W**j*r
                    D+=m[j]*dx
                    CD+=changes[:,j]*dx
            # D is independent of the pair radius given the observed input.
            # The actual continuous prior density in the same units is >= 1.
            # A floor regularizes the multiplier without changing its centering.
            g=N/np.maximum(D,1.)
            out[l][:,branch]=base/b+frac*(g*CD-CN)
            if check:extra[l][:,branch]=D
    if not all(np.isfinite(x).all()for x in out.values()):
        raise FloatingPointError('Nonfinite conditional label')
    return (out,extra)if check else out
