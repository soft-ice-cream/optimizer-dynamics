"""Sharp conversion from binary log-loss regret to AUC regret at fixed prior.

All logs are natural. The forecast is the half log odds. A numerical
optimizer chooses a dual slope only. The reported bound is evaluated
using convex trapezoidal upper quadrature, independent of root accuracy.
"""
from common import np
from math import log
from scipy.optimize import brentq
from scipy.special import spence,roots_legendre
from ends_geo_bound import gain

LN2=log(2.)
X,W=roots_legendre(128)
W=W*.5

def psi(x):
    z=abs(x)
    return z+np.log1p(np.exp(-2.*z))-LN2

def logsinh(x):
    if x<=0.:raise ValueError('Expected positive argument.')
    return x+np.log(-np.expm1(-2.*x))-LN2

def centre(a,mu):
    if a<0. or abs(mu)>=1.:raise ValueError('Need a >= 0 and an interior prior mean.')
    if a==0.:return float(np.arctanh(mu))
    if a<1.e-4:
        return np.arctanh(mu)+mu*a*a/3.-mu*(1.+mu*mu)*a**4/45.
    return .5*(logsinh(a*(1.+mu))-logsinh(a*(1.-mu)))

def primitive(x):
    """Integral of log cosh from zero to x."""
    z=abs(x)
    return np.sign(x)*(.5*z*z-z*LN2+.5*(spence(1.+np.exp(-2.*z))+np.pi**2/12.))

def values(a,mu):
    """Return c, C(a,mu), I_a and E[V*tanh(c+aV)] for a >= 0."""
    c=centre(a,mu)
    d=1.-mu*mu
    if a<1.e-5:
        return c,d*a*a/6.,d*a*a/6.,d*a/3.
    if a<=8.:
        h=c+a*X
        r=np.tanh(h)
        M=W@(X*r)
        I=W@gain(r)-gain(mu)
        C=a*M-I
    else:
        avg=(primitive(c+a)-primitive(c-a))/(2.*a)
        M=(.5*(psi(c+a)+psi(c-a))-avg)/a
        C=avg-c*mu+gain(mu)
        I=a*M-C
    return c,float(C),float(I),float(M)

def support(a,mu):
    if a<0. or abs(mu)>1.:raise ValueError('Invalid domain.')
    if abs(mu)==1.:return 0.
    return values(a,mu)[1]

def _select(B,mu):
    h=LN2-gain(mu)
    if B<=0.:return 0.
    if B>=h:return np.inf
    lo=0.;hi=1.
    while hi<65536. and values(hi,mu)[2]<B:hi*=2.
    if hi>=65536. and values(hi,mu)[2]<B:return hi
    return brentq(lambda a:values(a,mu)[2]-B,lo,hi,xtol=1.e-14,rtol=1.e-14)

def H(B,mu,n=4096):
    """Upper evaluation of H_mu(B). Exact arithmetic error bound before roundoff:
    for every positive trial slope the trapezoidal overestimate of its dual
    objective is at most min(a/(3*n**2), 1/(2*n**2))."""
    if not np.isfinite((B,mu)).all()or abs(mu)>=1. or B<0. or n<16:
        raise ValueError('Need a nonnegative budget and an interior prior mean.')
    d=1.-mu*mu
    if B==0.:return 0.
    # C''(a) = E[W] Var_{W}(V) <= d/3 (see the proof in Section 5.1).
    # The square-root envelope avoids cancellation as the budget vanishes.
    cap=min(d*.5,np.sqrt(B)*np.sqrt(2.*d/3.))
    if B<=1.e-12:return float(cap)
    a=_select(B,mu)
    if not np.isfinite(a):return float(cap)
    c=centre(a,mu)
    # Integrate with the current c. Even a suboptimal c gives an upper bound.
    area=np.trapezoid(psi(np.linspace(c-a,c+a,n+1)),dx=1./n)
    tol=32.*np.finfo(float).eps*(1.+abs(a)+abs(c))
    return float(min(cap,max(0.,(B+area-c*mu+gain(mu)+tol)/a)))

def bounds(p,budget,n=4096):
    """Return bounds for two distinct hypotheses.

    regret is an upper bound on the Bayes AUC gap given log-loss regret.
    ceiling is an upper bound on Bayes AUC given mutual information.
    """
    mu=2.*p-1.
    v=H(budget,mu,n)/(1.-mu*mu)
    return dict(regret=2.*v,ceiling=.5+v)
