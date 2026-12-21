"""Two-dimensional weak-moment controls from 66 Legendre moments at degree 4.

The continuous working-law normal equations follow from two integrations by
parts. This implementation intentionally differs from squaring the discretized
Stein residual on a tensor grid. It has the same continuous limit.
"""
from common import np
from math import factorial
from functools import lru_cache
from duo_moments import powers,truncate,AMP
from duo_precision import order
from duo_obs import natural

def eig(j):return j*(j+1)
@lru_cache(None)
def product(i,j):
    """Legendre product L_i L_j via the squared zero-order Wigner 3j symbol."""
    if i<0 or j<0:return ()
    out=[]
    for k in range(abs(i-j),i+j+1,2):
        s=(i+j+k)//2
        num=(2*k+1)*factorial(s)**2
        den=factorial(2*s+1)
        for a in (i,j,k):
            num*=factorial(2*(s-a))
            den*=factorial(s-a)**2
        out.append((k,num/den))
    return tuple(out)
def field(index,axis):
    a,b=index
    k=index[axis]
    if not k:return ()
    c=eig(k)/((eig(a)+eig(b))*(2*k+1))
    if axis==0:return ((a-1,b,c),(a+1,b,-c))
    return ((a,b-1,c),(a,b+1,-c))
@lru_cache(None)
def matrices(degree=4):
    ids=[tuple(map(int,p))for p in powers(degree)]
    size=len(ids)
    exponents=[(0,0)]+[tuple(map(int,p))for p in powers(2*degree+2)]
    ix={v:k for k,v in enumerate(exponents)}
    n=len(ix)
    upper=np.triu_indices(size)
    block=len(upper[0])
    mats=np.zeros((n,4*block+5*size))
    G0,G11,G12,G22,R=np.split(mats,np.arange(1,5)*block,axis=1)
    for l,(i,j) in enumerate(zip(*upper)):
        a,b=ids[i]
        c,d=ids[j]
        li=eig(a)+eig(b)
        lj=eig(c)+eig(d)
        for r,u in product(a,c):
            dx=.5*(eig(a)+eig(c)-eig(r))
            for s,v in product(b,d):
                dy=.5*(eig(b)+eig(d)-eig(s))
                k=ix[r,s]
                f=u*v
                G0[k,l]=f*(eig(a)*eig(c)+eig(b)*eig(d)+2.*dx*dy)/(li*lj)
                if j<5:R[k,5*i+j]=f*(dx+dy)/li
                if i<5:R[k,5*j+i]=f*(dx+dy)/lj
        for p,q,out in ((0,0,G11),(0,1,G12),(1,0,G12),(1,1,G22)):
            for u,v,f in field(ids[i],p):
                for x,y,g in field(ids[j],q):
                    for r,h in product(u,x):
                        for s,t in product(v,y):
                            out[ix[r,s],l]+=f*g*h*t
    prior=1./np.prod(2*powers(degree)+1.,axis=1)
    return mats,upper,np.array(exponents).T,prior

@lru_cache(None)
def rule(k,degree):
    x,w=np.polynomial.legendre.leggauss(k)
    v=np.ascontiguousarray(np.polynomial.legendre.legvander(x,2*degree+2))
    a,b=np.meshgrid(x,x,indexing='ij')
    flat=np.array([a.ravel(),b.ravel()])
    x0,x1=flat
    phi=np.stack([x0,x1,.5*(3.*x0*x0-1.),x0*x1,.5*(3.*x1*x1-1.)])
    return np.log(np.outer(w,w).ravel()*.25),v,np.ascontiguousarray(phi)

def moments(s,H,nodes,degree):
    logw,v,phi=rule(nodes,degree)
    z=natural(s,H)@phi
    z+=logw
    z-=z.max(axis=1,keepdims=True)
    np.exp(z,out=z)
    z/=z.sum(1,keepdims=True)
    u=v.T@(z.reshape(-1,nodes,nodes)@v)
    i,j=matrices(degree)[2]
    return np.ascontiguousarray(u[:,i,j])

def solve(mu,E,degree,jitter):
    transform,upper,_,diag=matrices(degree)
    d=len(diag)
    n=len(E)
    proj=mu@transform
    y11,y12,y22=E[:,0,0,None],E[:,0,1,None],E[:,1,1,None]
    parts=np.split(proj,len(upper[0])*np.arange(1,5),axis=1)
    a,g11,g12,g22,rhs=parts
    a+=g11*y11
    a+=g12*y12
    a+=g22*y22
    gram=np.empty((n,d,d))
    i,j=upper
    gram[:,i,j]=gram[:,j,i]=a
    c=np.arange(d)
    gram[:,c,c]+=jitter*diag
    B=np.linalg.solve(gram,rhs.reshape(n,d,5)).swapaxes(1,2)
    return B,mu[:,1:6]

def gate(law,M=None,degree=4,jitter=1.e-6,scale=1.):
    """Same argument order as duo_precision.gate. No extrapolation below 16 nodes."""
    if degree<2 or degree>6 or jitter<0 or scale<=0. or not np.isfinite(scale):
        raise ValueError("Bad polynomial degree, jitter or quadrature scale.")
    H=law['H']
    s=law['s']
    n=len(H)
    if s.shape!=(n,2)or H.shape!=(n,2,2):raise ValueError("Expected a quadratic two-gain working law")
    E=H if M is None or M is H else H+truncate(M-H)
    E=(AMP*AMP)*E
    g=np.maximum(16,np.ceil(order(s,H)*scale).astype(int))
    mu=np.empty((n,len(matrices(degree)[2][0])))
    for k in np.unique(g):
        use=np.flatnonzero(g==k)
        step=max(1,400000//(k*k))
        for j in range(0,len(use),step):
            sl=use[j:j+step]
            mu[sl]=moments(s[sl],H[sl],int(k),degree)
    if n<=1024:
        B,T=solve(mu,E,degree,jitter)
    else:
        values=[solve(mu[j:j+1024],E[j:j+1024],degree,jitter)for j in range(0,n,1024)]
        B,T=map(np.concatenate,zip(*values))
    if not np.isfinite(B).all() or not np.isfinite(T).all():raise ArithmeticError("Nonfinite moment controls")
    return B,T
