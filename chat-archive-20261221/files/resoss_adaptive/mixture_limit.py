"""Observed low-frequency mixture score, with no latent simulator inputs.

The score from predict is for the finite frozen experiment at theta=0.
It is an approximation on nonlinear data. For a conditionally unbiased training
label in the full nonlinear model use mixture_limit_mh.labels instead.
"""
from common import np
from math import log
from functools import lru_cache
from scipy.fft import dct
from scipy.special import softmax,logsumexp
from period_core import njit
D0=.465*.1375
V0=(.5**2+.5*1.75+1.75**2)/3.

@lru_cache(None)
def spectrum(K):
    if K<2:raise ValueError('At least two periods are required.')
    j=np.arange(1,K)
    t=.5*np.pi*j/K
    a=1./(4.*K*K*np.sin(t)**2)
    d=-2.*np.sqrt(2.)*a*np.cos(t)*(j%2)
    return a,d

def position(y):
    v=y.mean(1)
    return v/np.maximum(1.,abs(v)/1.6)

def averaged(z,m):
    return 1j*2.**(-.5*(m+1))*np.column_stack([m*z[:,0].conj()**(m-1)*z[:,1],z[:,0]**m])

def dct_columns(y):
    return dct(y,type=2,norm='ortho',axis=1,workers=1)[:,1:,:]

def physical_weights(m,tau,K,x,instant=False):
    # instant=True is the endpoint covariance from the theoretical model.
    a,d=spectrum(K)
    b=np.sqrt(K)*tau
    w=tau*K*(a if instant else a-1./(6*K*K))
    unit=x/np.maximum(1.e-30,abs(x))
    unit=np.where(abs(x)>1.e-30,unit,1.+0j)
    vel=averaged(x,m)*unit.conj()
    radii=abs(x)*np.array([[1.,m]])
    R=np.column_stack([vel.real,vel.imag])
    return w,d,b,unit,radii,R

def frame(y,m,tau,x=None,instant=True,polar=False):
    K=y.shape[1]
    if x is None:x=position(y)
    w,d,b,unit,radii,R=physical_weights(m,tau,K,x,instant)
    v=y*unit[:,None,:].conj()
    if polar:
        amp=np.maximum(.1,abs(x))
        v=abs(v)+1j*np.angle(v)*amp[:,None,:]
    z=dct_columns(v)
    U=np.concatenate([z.real,z.imag],axis=2)
    return U,w,d,b,radii,R

def legendre(n,a=0.,b=1.):
    x,w=np.polynomial.legendre.leggauss(n)
    return a+(b-a)*.5*(1.+x),w*.5

@lru_cache(None)
def thermal_nodes(k):
    # Gauss rule for the product of two independent uniforms. The tensor
    # Gauss rule supports the 2k-1 moments needed by the Lanczos recurrence.
    if k<1:raise ValueError('Use a positive quadrature order.')
    f,v=legendre(k,.18,.75);g,w=legendre(k,.055,.22)
    x=(f[:,None]*g).ravel()
    q=np.sqrt((v[:,None]*w).ravel())
    a=np.zeros((k,k))
    z=np.zeros_like(q)
    for j in range(k):
        y=x*q-z
        e=a[j,j]=np.dot(y,q)
        if j+1<k:
            y-=e*q
            b=a[j,j+1]=a[j+1,j]=np.linalg.norm(y)
            z=b*q
            q=y/b
    x,U=np.linalg.eigh(a)
    return x,U[0]**2

@lru_cache(None)
def grid(thermal=3,clock=5,flag='both'):
    if flag not in ('both','shared','independent','midpoint','linear'):raise ValueError('Unknown prior.')
    if flag=='linear':return np.array([[D0,D0,V0,.5]]),np.array([0.])
    D,p=thermal_nodes(thermal)
    V,q=legendre(clock,.5,1.75)
    if clock==1:V[:]=np.sqrt(V0)
    flags={'both':(0.,1.),'shared':(1.,),'independent':(0.,),'midpoint':(.5,)}[flag]
    nodes=[];mass=[]
    for i,a in enumerate(D):
        for j,b in enumerate(D):
            for k,v in enumerate(V):
                for t in flags:
                    nodes.append((a,b,v*v,t))
                    mass.append(p[i]*p[j]*q[k]/len(flags))
    return np.array(nodes),np.log(np.array(mass))

@njit
def _evidence(z,w,d,R,r,s2,nodes,odd):
    # Mode basis (radial_1, radial_2, tangential_1, tangential_2).
    # Each result gives log density aside from a common (2 pi)^-2J,
    # normalized score and complete directional information.
    n,M=z.shape[0],nodes.shape[1]
    values=np.empty((n,M,3))
    for i in range(n):
        ii=0 if nodes.shape[0]==1 else i
        s=s2[i,0];t=s2[i,1]
        p=r[i,0];q=r[i,1]
        X,Y,U,V=R[i,0],R[i,1],R[i,2],R[i,3]
        for k in range(M):
            A=nodes[ii,k,0];B=nodes[ii,k,1];C=nodes[ii,k,2];flag=nodes[ii,k,3]
            l=f=h=0.
            for j in range(len(w)):
                if odd and j%2==1:continue
                a=s+w[j]*A;b=t+w[j]*B
                c=w[j]*C
                g=a+c*p*p;e=b+c*q*q;u=c*flag*p*q
                det=a*b+c*(a*q*q+b*p*p)+c*c*p*p*q*q*(1.-flag*flag)
                x=z[i,j,0];y=z[i,j,1];v=z[i,j,2];w0=z[i,j,3]
                ti=(e*v-u*w0)/det;tj=(g*w0-u*v)/det
                rx=x/a;ry=y/b
                l+=log(a*b*det)+x*rx+y*ry+v*ti+w0*tj
                f+=d[j]*(X*rx+Y*ry+U*ti+V*tj)
                h+=d[j]*d[j]*(X*X/a+Y*Y/b+(U*U*e+V*V*g-2.*U*V*u)/det)
            values[i,k,0]=-.5*l
            values[i,k,1]=f
            values[i,k,2]=h
    return values

def evidence(z,w,d,R,r,s2,nodes,odd=False):
    if nodes.ndim==2:nodes=nodes[None]
    n=len(z)
    if len(nodes) not in (1,n) or nodes.shape[2]!=4:raise ValueError('Bad candidate pool shape.')
    if z.shape!=(n,len(w),4) or R.shape!=(n,4) or r.shape!=(n,2) or d.shape!=w.shape or s2.shape!=(n,2):
        raise ValueError('Incompatible observations, weights or geometry.')
    vals=_evidence(*[np.ascontiguousarray(o,dtype=float)for o in (z,w,d,R,r,s2,nodes)],odd)
    if not np.isfinite(vals).all():raise ArithmeticError('Nonfinite mixture evidence.')
    return vals

def sensor(y,estimator='diff'):
    K=y.shape[1]
    if estimator=='diff':
        s=np.mean(abs(np.diff(y,axis=1))**2,axis=1)/4.
    elif estimator in ('high','band'):
        cutoff=max(1,K//2 if estimator=='high' else int(np.sqrt(K)))
        v=dct_columns(y)[:,cutoff-1:,:]
        s=np.mean(abs(v)**2,axis=1)/2.
    else:raise ValueError('Unknown sensor estimator.')
    return np.clip(s,.018**2,.16**2)

def distribution(y,m,tau,*,thermal=3,clock=5,flag='both',estimator='diff',modes=None,
                 odd=False,instant=True,polar=False,s2=None,x=None):
    if not (np.iscomplexobj(y) and y.ndim==3 and y.shape[2]==2 and y.shape[1]>=2):
        raise ValueError('Expect [records, periods, 2] complex observations.')
    if m not in (1,2,3)or not tau>0. or not np.isfinite(y).all():raise ValueError('Invalid inputs.')
    z,w,d,b,r,R=frame(y,m,tau,x,instant,polar)
    J=len(w) if modes is None else min(int(modes),len(w))
    if J<1:raise ValueError('At least one nonzero DCT mode is required.')
    if s2 is None:s2=sensor(y,estimator)
    if np.min(s2)<=0.:raise ValueError('Positive noise floor required.')
    nodes,lw=grid(thermal,clock,flag)
    vals=evidence(z[:,:J],w[:J],d[:J],R,r,s2,nodes,odd)
    lp=vals[:,:,0]+lw
    weights=softmax(lp,axis=1)
    return dict(weights=weights,logweights=lp-logsumexp(lp,axis=1,keepdims=True),
                score=b*vals[:,:,1],information=b*b*vals[:,:,2],nodes=nodes,
                posterior_shared=weights@nodes[:,3],sensor=s2,position=position(y) if x is None else x)

def predict(y,m,tau,**kwargs):
    """Use Y and known design only. Returns a score for theta in physical units."""
    if 'x' in kwargs or 's2'in kwargs:raise ValueError('Deployment does not take latent inputs.')
    t=distribution(y,m,tau,**kwargs)
    return np.sum(t['score']*t['weights'],axis=1)

def prior_posterior_moments(y,m,tau,amp=.8,order=32,**kwargs):
    """Return frozen posterior means of theta and theta^2 for a uniform prior."""
    if 'x' in kwargs or 's2'in kwargs:raise ValueError('Deployment does not take latent inputs.')
    t=distribution(y,m,tau,**kwargs)
    h,p=legendre(order,-amp,amp)
    z=t['score'][:,:,None]*h-.5*t['information'][:,:,None]*h**2
    w=softmax(logsumexp(z+t['logweights'][:,:,None],axis=1)+np.log(p),axis=1)
    return w@h,w@(h*h)
