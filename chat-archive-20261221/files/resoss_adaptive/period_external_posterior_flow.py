"""Independent inverse-map checks. This file imports no experiment modules."""
import os
for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[variable]="1"
from itertools import product
from functools import lru_cache
import math
import numpy as np
from numba import njit
from scipy.special import ndtr,roots_legendre
from scipy.integrate import solve_ivp


def lipschitz(c):
    """Uniform bound over all x in R and a in [0,1] for one coefficient vector."""
    radii=np.array([.607,1.,.416,.304])
    x,y=c[...,::2],c[...,1::2]
    return np.maximum(np.abs(x+y)@radii,np.abs(x-y)@radii)


def positivity(L,steps=24):
    """Enclose the four stage sensitivities by a box, not a sample of x."""
    z=L/steps
    def vertex(s):
        p,q,r,t=[k*z for k in s]
        q*=1.+p/2.
        r*=1.+q/2.
        t*=1.+r
        return 1.+(p+t+2.*(q+r))/6.
    return min(vertex(s) for s in product((-1.,1.),repeat=4))


@njit
def speed(z,a,c):
    # Evaluate the basis explicitly. Complex arguments give the derivative
    # of the entire 24-step map without differentiating any individual stage.
    r=np.sqrt(2.-a*a)
    w=z*a/r
    v=2.*a*a-1.
    p=(c[0]+c[1]*v)+w*(c[2]+c[3]*v)+(.5*w*w)*(c[4]+c[5]*v)+(.25*w*w*w)*(c[6]+c[7]*v)
    return p*np.exp(-w*w/2.)/r


@njit
def integrate(z,c,n,backward):
    step=1./n
    if backward:
        step=-step
    for i in range(n):
        a=(n-i)/n if backward else i/n
        t=a+step/2.
        k1=step*speed(z,a,c)
        k2=step*speed(z+k1/2.,t,c)
        k3=step*speed(z+k2/2.,t,c)
        k4=step*speed(z+k3,a+step,c)
        z+=(k1+k4)/6.+(k2+k3)/3.
    return z


@njit
def reverse(z,c,n=24):
    out=np.empty((len(z),2))
    delta=1.e-22
    for j in range(len(z)):
        u=integrate(complex(z[j],delta),c[j],n,True)
        if not u.imag>0.:
            raise ValueError("nonpositive derivative from complex step")
        out[j,0]=u.real
        out[j,1]=np.log(u.imag/delta)
    return out


@njit
def integral(c,n,nodes,weights,backward=False):
    ans=np.empty(len(c))
    for j in range(len(c)):
        v=0.
        for i in range(len(nodes)):
            u=integrate(nodes[i],c[j],n,backward)
            v+=weights[i]*math.erf(u/np.sqrt(2.))
        ans[j]=-.8*v if backward else .8*v
    return ans


@lru_cache(None)
def density_rule(degree):
    x,w=roots_legendre(degree)
    x=10.*x
    w=(10./np.sqrt(2.*np.pi))*w*np.exp(-.5*x*x)
    return x,w


def cdf_mean(c,n=24,degree=192):
    # E theta / .8 = -E_{Z~N(0,1)} erf(R(Z)/sqrt(2)), where R is
    # the inverse density map. Truncation error at 10 standard deviations
    # is bounded by 2 Phi(-10) before multiplying by 0.8.
    x,w=density_rule(degree)
    return integral(c,n,x,w,True)


def mean(c,n=24,degree=24):
    x,w=np.polynomial.hermite.hermgauss(degree)
    return integral(c,n,np.sqrt(2.)*x,w/np.sqrt(np.pi))


def values(z,c,n=24):
    a=reverse(z,c,n)
    return np.column_stack([.5*(z*z-a[:,0]**2)+a[:,1],ndtr(a[:,0])])


def reference(z,c):
    """Independent continuous ODE and variational integration for selected rows."""
    def fun(a,u):
        znow=u[:len(z)]
        coeff=c[:,::2]+(2.*a*a-1.)*c[:,1::2]
        b1,b2,b3,b4=coeff.T
        r=1./np.sqrt(2.-a*a)
        x=znow*(a*r)
        y=np.exp(-.5*x*x)
        drift=(b1+b2*x+.5*b3*x*x+.25*b4*x**3)*y*r
        derivative=a*r*r*y*(-b1*x+b2*(1.-x*x)+b3*(x-.5*x**3)+.25*b4*(3.*x*x-x**4))
        return np.concatenate((drift,derivative))
    out=solve_ivp(fun,(1.,0.),np.concatenate([z,np.zeros_like(z)]),method="DOP853",rtol=1.e-12,atol=3.e-14)
    if not out.success:
        raise ArithmeticError(out.message)
    x,j=np.split(out.y[:,-1],2)
    return np.column_stack([.5*(z*z-x*x)+j,ndtr(x)])
