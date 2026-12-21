"""First angular-curvature correction for weak-clock Gaussian mixtures.

The clock-standardized coordinate W and the circularized endpoint G are
independent standard normals. This code integrates a cubic polynomial in
(G,W) exactly. An independent conditional-order implementation is included.
"""
from common import np
from gramaudit_phase_erm import decode,layout
from phaseop import clock_std

def geometric(meta):
    d=meta['d']
    J=np.zeros((4,4))
    J[::2,1::2]=-np.diag(d.freq)
    J[1::2,::2]=np.diag(d.freq)
    b=meta['b']
    M=clock_std(d)*(meta['W']@J@meta['L'])
    return b,M,.5*(M@b)

def cubature():
    e=np.sqrt(5.)*np.eye(5)
    x=np.vstack([e,-e])
    return x[:,:4],x[:,4]

def polynomial(theta,meta,G,w):
    """Conditional expectation of the perturbation of the component NLL."""
    b,M,a=geometric(meta)
    v,A=decode(theta,4)
    P=np.eye(4)+A
    u=P@b
    B=G@P-v
    E=G@M.T
    s=1./(1.+b@u)
    x=s*(B@b-w)
    h=x*x+s
    j=x*(x*x+3.*s)
    return (B@a+E@u)*h-(E*B).sum(1)*x-(u@a)*j

def sample_angle(theta,meta,G,w):
    """Exact centered correction in the loss difference relative to theta=0."""
    if meta['d'].nu==0.:return np.zeros(len(G))
    z=np.zeros_like(theta)
    A,t=cubature()
    f=lambda Y,u:polynomial(theta,meta,Y,u)-polynomial(z,meta,Y,u)
    return f(A,t).mean()-f(G,w)

def cubics(G,w):
    x=np.column_stack([G,w,np.ones(len(w))])
    return x.mean(0),np.einsum('na,nb,nc->abc',x,x,x)/len(x)

def angle_control(meta,G,w):
    """Precontract mean minus empirical centered cubic moments."""
    if meta['d'].nu==0.:return None
    b,M,a=geometric(meta)
    q0,T0=cubics(*cubature())
    q,T=cubics(G,w)
    q=q0-q
    T=T0-T
    # Affine factors are represented by row 0 (constant) and rows 1--14.
    d=np.zeros((15,7))
    P=np.zeros((15,4,4))
    v=np.zeros((15,4))
    P[0]=np.eye(4)
    P[5:]=layout(4)[2]
    v[1:5]=np.eye(4)
    u=P@b
    D=u@b
    D[0]+=1.
    d[:,:4]=u
    d[0,4]=-1.
    d[:,5]=-v@b
    d[0,6]=1.
    L=np.zeros((15,6))
    L[:,:4]=P@a+u@M
    L[:,5]=-v@a
    A=np.zeros((15,6,6))
    A[:,:4,:4]=P@M
    A[:,5,:4]=-v@M
    J=np.einsum('pij,ijk->pk',A,T)
    l=u@a
    control=(q,T,L,J,l,D,d)
    zero=angle_derivatives(np.zeros(14),control,0.)[0]
    return control,zero

def angle_derivatives(theta,arrays,offset):
    q,T,L,J,l,D,d=arrays
    x=np.r_[1.,theta]
    den=x@D
    z=x@d/den
    u,h=z[:6],z[6]
    dz=(d[1:]-D[1:,None]*z)/den
    c=x@L
    t=x@J
    s=x@l
    R=T@u
    y=R@u
    w=q@u
    direct=L@(y+h*q)-J@u-l*(u@y+3.*h*w)
    value=x@direct-offset
    mixed=np.empty((15,7))
    mixed[:,:6]=2.*L@R-J-3.*l[:,None]*(y+h*q)
    mixed[:,6]=L@q-3.*l*w
    g1=x@mixed
    g2=dz@g1
    grad=direct[1:]+g2
    K=np.zeros((7,7))
    K[:6,:6]=2.*(T@c)-6.*s*R
    K[:6,6]=K[6,:6]=-3.*s*q
    H=mixed[1:]@dz.T-D[1:,None]*g2/den
    hess=H+H.T+dz@K@dz.T
    return value,grad,hess

def evaluate_angle(theta,control):
    if control is None:return 0.,np.zeros_like(theta),np.zeros((len(theta),len(theta)))
    return angle_derivatives(theta,*control)
