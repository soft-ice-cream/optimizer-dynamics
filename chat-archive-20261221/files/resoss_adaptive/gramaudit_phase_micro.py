"""Exact first/second thermal variations of the unsimplified microstep map.

All steps of this transition have full kicks. The conditional moments use
only the clock path. The nonlinear endpoint is produced by coframe_system.
"""
from common import np
from coframe_system import stack,S,njit,derivatives
from math import sqrt,cos,sin,pi

@njit
def _variations(z,t,e,c,g,b,h,nu,detune,m):
    n,K=e.shape[:2]
    mean=np.empty((n,4))
    first=np.empty((n,4))
    second=np.empty((n,4))
    second_mean=np.empty((n,4))
    first_cov=np.empty((n,4,4))
    A=np.empty((4,4))
    R=np.empty((4,4))
    tmp=np.empty((4,4))
    nr=np.empty(4)
    nu1=np.empty(4)
    nv=np.empty(4)
    nw=np.empty(4)
    for i in range(n):
        phi=0.
        r=z.copy()
        u=np.zeros(4)
        v=np.zeros(4)
        w=np.zeros(4)
        P=np.zeros((4,4))
        for k in range(K):
            for j in range(S):
                f=derivatives(sqrt(2.)*r[0],sqrt(2.)*r[2],m)
                dphi=nu*sqrt(h)*c[i,k,j]
                phi+=dphi
                for l in range(2):
                    ang=(2.*pi/S+dphi)*(1 if l==0 else m)+(h*detune if l else 0.)
                    rot=complex(cos(ang),sin(ang))
                    p=2*l
                    a=h*g[l]*t[l]
                    dom=a/sqrt(2.)
                    dr=g[l]
                    dx=a*f[2+l]
                    dy=a*f[3+l]
                    h1=dom*f[5+l]
                    h2=2.*dom*f[6+l]
                    h3=dom*f[7+l]
                    for q in range(4):
                        zz=(dr if q==p+1 else 0.)+(dx if q==0 else dy if q==2 else 0.)
                        val=rot*complex(1. if q==p else 0.,zz)
                        A[p,q]=val.real
                        A[p+1,q]=val.imag
                    x=rot*complex(r[p],dr*r[p+1]+dom*f[l])
                    y=rot*complex(u[p],dr*u[p+1]+dx*u[0]+dy*u[2]-b[l]*e[i,k,l,j]/sqrt(2.))
                    q1=h1*u[0]*u[0]+h2*u[0]*u[2]+h3*u[2]*u[2]
                    q2=h1*P[0,0]+h2*P[0,2]+h3*P[2,2]
                    y1=rot*complex(v[p],dr*v[p+1]+dx*v[0]+dy*v[2]+q1)
                    y2=rot*complex(w[p],dr*w[p+1]+dx*w[0]+dy*w[2]+q2)
                    nr[p]=x.real
                    nr[p+1]=x.imag
                    nu1[p]=y.real
                    nu1[p+1]=y.imag
                    nv[p]=y1.real
                    nv[p+1]=y1.imag
                    nw[p]=y2.real
                    nw[p+1]=y2.imag
                    var=.5*b[l]**2
                    R[p,p]=var*rot.imag**2
                    R[p+1,p+1]=var*rot.real**2
                    R[p+1,p]=R[p,p+1]=-var*rot.imag*rot.real
                for p in range(4):
                    r[p]=nr[p]
                    u[p]=nu1[p]
                    v[p]=nv[p]
                    w[p]=nw[p]
                    for q in range(4):
                        s=0.
                        for a0 in range(4):s+=A[p,a0]*P[a0,q]
                        tmp[p,q]=s
                for p in range(4):
                    for q in range(p,4):
                        s=R[p,q]if p//2==q//2 else 0.
                        for a0 in range(4):s+=tmp[p,a0]*A[q,a0]
                        P[p,q]=s
                        P[q,p]=s
        A.fill(0.)
        for l in range(2):
            ang=-phi*(1 if l==0 else m)
            a=complex(cos(ang),sin(ang))
            p=2*l
            A[p,p]=a.real
            A[p,p+1]=-a.imag
            A[p+1,p]=a.imag
            A[p+1,p+1]=a.real
            for q in range(2):
                mean[i,p+q]=A[p+q,p]*r[p]+A[p+q,p+1]*r[p+1]
                first[i,p+q]=A[p+q,p]*u[p]+A[p+q,p+1]*u[p+1]
                second[i,p+q]=A[p+q,p]*v[p]+A[p+q,p+1]*v[p+1]
                second_mean[i,p+q]=A[p+q,p]*w[p]+A[p+q,p+1]*w[p+1]
        first_cov[i]=A@P@A.T
    return mean,first,second,second_mean,first_cov

def variations(meta,e,c):
    a,d=meta['a'],meta['d']
    return _variations(stack(a['z'])[0],a['t'][0],e,c,*d.factors,d.h,d.nu,d.detune,d.m)

def zero_variation(meta):
    d=meta['d']
    e=np.zeros((1,d.K,2,S))
    c=np.zeros((1,d.K,S))
    r,u,v,w,P=variations(meta,e,c)
    W=meta['W']
    if abs(r[0]-meta['center']).max()>2.e-11:raise ArithmeticError('No-heat endpoint mismatch')
    return W@w[0],W@P[0]@W.T

def micro_moments(U,T,B,P,b,w,average):
    """Zero-mean conditional microstep controls even when the clock is strong."""
    d=T-B+average
    r=U[:,:,None]*T[:,None,:]
    dv=U+d
    X=w[:,None]*b
    C=.5*(U[:,:,None]*U[:,None,:]-P)+r+X[:,:,None]*dv[:,None,:]
    return U+T-B+X,C+C.swapaxes(1,2)+(w*w-1.)[:,None,None]*np.outer(b,b),b,1.
