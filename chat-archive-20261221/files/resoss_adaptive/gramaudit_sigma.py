"""Conditional sensor charts with a fixed number of nearby competitors.

The charts are independent of the sensor innovations. Standard deviations are
uniform, not their squares. The selection metric assumes known hidden diffusion
coefficients and the scalar feature J=1. All orbits are training-only.
"""
from common import np,save
from functools import lru_cache
from scipy.integrate import quad
from scipy.optimize import brentq,minimize_scalar
from readrisk_core import response
from posterior_gate import AMP

LO,HI=.018,.16


def normal_mmse(p,alpha,step=.03,weights=None):
    """E Var(X | X+G), X on {0,2 alpha,...,2(p-1) alpha}, G standard normal."""
    u=2.*alpha*np.arange(p)
    if weights is None:weights=np.full(p,1./p)
    left=-11.
    right=11.+u[-1]
    y=np.linspace(left,right,1+int(np.ceil((right-left)/step)))
    d=u[None,:]-y[:,None]
    w=np.exp(-.5*d*d)*weights
    mean=np.sum(w*d,axis=1)/w.sum(1)
    return np.sum(w*(d-mean[:,None])**2)*(y[1]-y[0])/np.sqrt(2.*np.pi)


def binary(alpha):
    """Independent quadrature for r2 and its logarithmic derivative."""
    def m(k):
        v=quad(lambda x:x**k*np.exp(-.5*x*x)/np.cosh(alpha*x),
               0.,12.,epsabs=1.e-13,epsrel=1.e-13)
        return v[0]*np.sqrt(2./np.pi)
    z=m(0)
    return alpha**2*np.exp(-.5*alpha**2)*z,1.-alpha**2+m(2)/z


@lru_cache(None)
def optimum(p):
    if p<2:raise ValueError('At least two nodes')
    if p==2:
        alpha=brentq(lambda x:binary(x)[1],1.,np.sqrt(2.),xtol=1.e-14)
        return alpha,binary(alpha)[0]
    # A numerical candidate, no global optimality claim for p > 2.
    res=minimize_scalar(lambda a:-normal_mmse(p,a),bounds=(.001,2.3),
                        method='bounded',options={'xatol':1.e-10})
    return res.x,-res.fun


def geometric(sigma,count):
    """Half-open geometric blocks. The prior puts zero mass on either endpoint."""
    sigma=np.asarray(sigma)
    if not np.isfinite(sigma).all() or np.min(sigma)<LO or np.max(sigma)>=HI:
        raise ValueError('Expected prior standard deviation in [.018,.16)')
    if count<1:raise ValueError(count)
    ratio=np.log(HI/LO)/count
    j=np.clip(np.floor(np.log(sigma/LO)/ratio).astype(int),0,count-1)
    a=LO*np.exp(j*ratio)
    b=np.where(j==count-1,HI,a*np.exp(ratio))
    return a,b


def nearby(sigma,K,p,alpha=None):
    """p local candidates per coordinate, first candidate equals true sigma."""
    if alpha is None:alpha=optimum(p)[0]
    count=max(1,int(np.rint(np.sqrt(K)*np.log(HI/LO)/(p*alpha))))
    a,b=geometric(sigma,count)
    step=(b-a)/p
    ix=np.clip(np.floor((sigma-a)/step).astype(int),0,p-1)
    y=(ix[...,None]+np.arange(p))%p
    return sigma[...,None]+(y-ix[...,None])*step[...,None],.5*(a+b)


def tensor(sigma,K,p,alpha=None):
    z=nearby(sigma,K,p,alpha)[0]
    return np.stack([np.repeat(z[:,0],p,axis=1),np.tile(z[:,1],(1,p))],axis=-1)


def fixed(sigma,p):
    """Conventional shifted grid spanning the entire prior."""
    step=(HI-LO)/p
    x=(sigma-LO)/step
    index=np.clip(np.floor(x).astype(int),0,p-1)
    y=(index[...,None]+np.arange(p))%p
    z=sigma[...,None]+(y-index[...,None])*step
    return np.stack([np.repeat(z[:,0],p,axis=1),np.tile(z[:,1],(1,p))],axis=-1)


def geometry(x,c,m,K,la):
    """DCT covariance pieces in the radial and tangential frame."""
    j=np.arange(1,K,2)
    a=np.pi*j/(2.*K)
    w=1./(4.*K*K*np.sin(a)**2)
    d=-2.*np.sqrt(2.)*w*np.cos(a)
    R=response(x,m)*x.conj()/abs(x)
    r=abs(x)*np.array([1.,m])
    return R,d,la*w[None,:],c[:,:2],c[:,2],r,c[:,3]


def information(x,sigma,c,m,K,la,truncate=None,sine=None):
    """Threshold matrix M for J=1 or J=sin(gwhite/sine), given c.

    c stores the two thermal products, squared base speed and shared-clock
    bit. Passing truncate=M uses at most M odd modes for selecting the chart.
    The posterior itself must retain all modes.
    """
    R,d,w,D,v,r,flag=geometry(x,c,m,K,la)
    d,w=d[:truncate],w[:,:truncate]
    S=sigma**2
    a=S[:,0:1]+w*D[:,0:1]
    b=S[:,1:2]+w*D[:,1:2]
    clock=w*v[:,None]
    p,q=r[:,0:1],r[:,1:2]
    g=a+clock*p*p
    e=b+clock*q*q
    cross=clock*p*q*flag[:,None]
    det=a*b+clock*(b*p*p+a*q*q)+clock**2*p*p*q*q*(1.-flag[:,None]**2)
    u=e/det
    v=g/det
    t=-cross/det
    y0=u*R[:,0:1].imag+t*R[:,1:2].imag
    y1=v*R[:,1:2].imag+t*R[:,0:1].imag
    W=np.empty((len(sigma),2,2))
    W[:,0,0]=((R[:,0:1].real**2/a**3+y0*y0*u)@(d*d))*S[:,0]**2
    W[:,1,1]=((R[:,1:2].real**2/b**3+y1*y1*v)@(d*d))*S[:,1]**2
    W[:,0,1]=W[:,1,0]=((y0*y1*t)@(d*d))*S.prod(axis=1)
    W*=(AMP/3.)**2
    if sine is None:return W
    # g and each derivative of H are jointly Gaussian when c is given.
    # k is Cov(g, A/6 grad_logsigma H), and variance is Var(g).
    q=R/S
    val=(q[:,0:1].real**2*a+q[:,1:2].real**2*b+
         q[:,0:1].imag**2*g+q[:,1:2].imag**2*e+
         2.*q[:,0:1].imag*q[:,1:2].imag*cross)
    variance=(val@(d*d))*(AMP/3.)**2
    k=-np.column_stack([(R[:,0:1].real**2/a+R[:,0:1].imag*y0)@(d*d),
                        (R[:,1:2].real**2/b+R[:,1:2].imag*y1)@(d*d)])*(AMP/3.)**2
    fac=np.exp(-2.*variance/sine**2)[:,None,None]
    return .5*(1.-fac)*W+(2./sine**2)*fac*k[:,None,:]*k[:,:,None]


def axis(x,sigma,c,m,K,la,truncate=None,alpha=None):
    """Use one binary swap on the blockwise most informative coordinate."""
    vals,center=nearby(sigma,K,2,alpha)
    W=information(x,center,c,m,K,la,truncate)
    ix=(W[:,1,1]>W[:,0,0]).astype(int)
    other=sigma.copy()
    j=np.arange(len(sigma))
    other[j,ix]=vals[j,ix,1]
    return np.stack([sigma,other],axis=1)


def oriented(x,sigma,c,m,K,la,exponent=.25,truncate=None,alpha=None):
    """Blockwise translation parallel to the top eigenvector of M.

    Leave unpaired boundary points as singletons (the same point twice).
    """
    if alpha is None:alpha=optimum(2)[0]
    count=max(1,int(np.rint(K**exponent)))
    a,b=geometric(sigma,count)
    center=.5*(a+b)
    W=information(x,center,c,m,K,la,truncate)
    v=np.linalg.eigh(W)[1][:,:,-1]
    sign=np.where(v[:,0]<0.,-1.,1.)
    shift=alpha*center*v*sign[:,None]/np.sqrt(K)
    k=np.floor(np.sum((sigma-a)*shift,axis=1)/np.sum(shift*shift,axis=1)).astype(int)
    other=sigma+(1.-2.*(k%2))[:,None]*shift
    inside=np.all((other>=a)&(other<b),axis=1)
    other[~inside]=sigma[~inside]
    return np.stack([sigma,other],axis=1)


def main():
    rows=[]
    for p in (2,3,4,5,6,8,12,16,24,32):
        a,r=optimum(p)
        q=normal_mmse(p,a,step=.012)
        diff=abs(q-r)
        assert diff<1.e-11 and 0.<r<1.
        rows.append(dict(nodes=p,alpha=a,efficiency=r,quad_diff=diff,
                         derivative=binary(a)[1] if p==2 else '',
                         small=normal_mmse(p,.5*a),large=normal_mmse(p,1.5*a)))
        print(p,a,r,diff,flush=True)
    save('gramaudit_sigma_const',rows)


if __name__=='__main__':main()
