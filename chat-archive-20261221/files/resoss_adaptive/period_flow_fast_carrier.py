"""Independent carrier regression and static-information clock comparisons.

This file deliberately fits instantaneous physical forces to phase tangents.
It does not call the resonant drift formula. A full two-coordinate regression
with the averaged noise metric reproduces that formula on unsaturated waves.
"""
from common import np
from numba import njit
from math import sqrt,cos,sin,pi
from period_core import S,TAU
from period_bounded import derivatives
from period_shift import mask,smooth

@njit
def _carrier(z,m,F,gamma,nu,shared,step,bounded):
    n,K=z.shape[:2]
    out=np.empty((n,K,2,2))
    rot=np.empty((2,S),np.complex128)
    for l in range(2):
        for j in range(S):
            omega=2.*pi*j*(1 if l==0 else m)/S
            rot[l,j]=sqrt(2.)*complex(cos(omega),sin(omega))
    xy=np.empty(2);xx=np.empty(2);rr=np.empty(2)
    for i in range(n):
        for k in range(K):
            xy.fill(0.);xx.fill(0.);rr.fill(0.)
            for j in range(S):
                a=rot[0,j]*z[i,k,0];b=rot[1,j]*z[i,k,1]
                q=a.real;w=b.real
                if bounded:
                    d=derivatives(q,w,m)
                    u=d[0];v=d[1]
                else:u=m*q**(m-1)*w;v=q**m
                xy[0]+=q*u;xy[1]+=w*v
                xx[0]+=q*q;xx[1]+=w*w
                rr[0]+=q*q+a.imag**2;rr[1]+=w*w+b.imag**2
            for j in range(2):
                top=0.;bottom=1.
                for l in range(2):
                    f=F[i,l]*gamma[i,l]*(2. if j==0 else 4.)*S
                    c=nu[i,l]*xy[l]/f
                    r=nu[i,l]**2*(rr[l] if j==0 else xx[l])/f
                    out[i,k,l,j]=sqrt(step)*c/(1.+r)
                    top+=c;bottom+=r
                if shared[i]:
                    out[i,k,0,j]=sqrt(step)*top/bottom
                    out[i,k,1,j]=sqrt(step)*top/bottom
    return out

def directions(data,m,y,tau=TAU,bounded=True):
    """Two-component and momentum-only weighted least squares, [n,K,2,2]."""
    if m not in (1,2,3) or not np.isfinite(tau) or tau<=0.:
        raise ValueError('Invalid frequency or time')
    z=smooth(data,y,tau)
    return _carrier(z,int(m),data[2],data[3],data[5],mask(data),float(tau)/(S*z.shape[1]),bool(bounded))

def reflect(data,first,second):
    """Apply the physical sign symmetry to both noises and initial conditions."""
    s=np.array([first,second],float)
    if not np.all(abs(s)==1.):raise ValueError('Signs must be +/-1')
    return (data[0]*s,data[1]*s,*data[2:7],data[7]*s[None,None,:,None],
            data[8],data[9]*s[None,None,:,None])
