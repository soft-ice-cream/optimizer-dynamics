"""Conditional three-moment controls. Uses the original 32-step code and its exact noise replay.
Array order: observations (...,2) complex, labels (N,lag,3) ordered X,Y,Y*conj(X).
No model fitting or file writing. Measurement noise is analytically integrated by default.
"""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'reference' if (ROOT/'reference').is_dir() else ROOT.parent/'resoss_slow'
sys.path[:0]=[str(SOURCE/'physics'),str(SOURCE)]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy.special import i0e,i1e
import generate as gen
from control import attenuation, unit, labels
from orbit import orbit
from audit_control.cartesian import whiten
from audit_control.deterministic import trajectory

GRID=(1,2,4,8)
K=np.array([1.,2.])
def init(p):return (p['q']-1j*p['p'])/np.sqrt(2.)
def rows(p,idx):return {k:v[idx] for k,v in p.items()}
def expose(p,state):
    return dict(p,q=np.sqrt(2.)*state.real,p=-np.sqrt(2.)*state.imag)
def vec(a,b):return np.stack((a,b),-1)
def stack(a,b):return np.stack((a,b,b*a.conj()),-1)
def N(z,p):
    a,b=z.T
    c=1j*p['kappa']/np.sqrt(2.)
    return vec(c*a.conj()*b,.5*c*a*a)
def DN(z,p,v):
    a,b=z.T
    u,w=v.T
    c=1j*p['kappa']/np.sqrt(2.)
    return vec(c*(u.conj()*b+a.conj()*w),c*a*u)
def F(z,std):
    """Average the actual training label over independent future Gaussian measurements."""
    f1,f2=attenuation(abs(z)/std)
    r=unit(z)
    return stack(f2[...,0]*r[...,0]**2,f1[...,1]*r[...,1])
def moment(p,z,h,eps,resonant=False):
    """Linear transition moment, or nonlinear deterministic-orbit continuation approximation."""
    if h==0:return F(z,p['sigma'])
    t=h*eps
    v=-np.expm1(-2*p['gamma']*t)*p['force']*.5+p['sigma']**2
    if resonant:m=orbit(p,z,eps,grid=(h,))[:,0]
    else:m=z*np.exp(t*(-p['gamma']+1j*p['delta'][:,None]*np.array([0.,1.])))
    y=F(m,np.sqrt(v))
    e=np.exp(-2*p['clock']**2*t)
    y[:,:2]*=e[:,None]
    y[:,2]*=np.where(p['shared'],1.,e**2)
    return y
def radial(z,s,k):
    """Returns c,c',c'' in the regular expression z**k c(|z|**2); derivatives in |z|**2."""
    import math
    t=1./((4 if k==1 else 2)*s**2)
    x=t*(z.real**2+z.imag**2)
    h=np.maximum(.1,x)
    if k==1:
        f=i0e(h);g=i1e(h)
        a=f+g;b=-g/h;c=((h+2)*g-h*f)/h**2
        scale=np.sqrt(np.pi/8.)/s
        # series for exp(-x)*(I0+I1)
        poly=np.array([(-1.)**j*math.comb(2*j,j)/(2.**j*math.factorial(j+1)) for j in range(15)])
    else:
        e=np.exp(-h)
        a=(h-1.+e)/h**2;b=(2.-h-(h+2)*e)/h**3;c=(2*h-6.+(h*h+4*h+6)*e)/h**4
        scale=t
        poly=np.array([(-1.)**j/math.factorial(j+2) for j in range(15)])
    small=x<.1
    if small.any():
        for y in (a,b,c):
            y[small]=np.polynomial.polynomial.polyval(x[small],poly)
            poly=np.polynomial.polynomial.polyder(poly)
    return scale*a,scale*t*b,scale*t*t*c
def scalar_jet(z,v,w,dw,std,k):
    # Derivatives in v, w and v applied to (w applied to F); dw is D_v w.
    c,b,a=radial(z,std,k)
    u=2*(z.conj()*v).real;t=2*(z.conj()*w).real
    ut=2*(v.conj()*w+z.conj()*dw).real
    y=z**k;dv=k*z**(k-1)*v;dn=k*z**(k-1)*w
    d2=k*z**(k-1)*dw+(2*v*w if k==2 else 0.)
    return y*c,dv*c+y*b*u,dn*c+y*b*t,d2*c+b*(dv*t+dn*u+y*ut)+a*y*u*t
def jets(z,p,v,w,dw):
    A,U,V,W=scalar_jet(z[:,0],v[:,0],w[:,0],dw[:,0],p['sigma'][:,0],2)
    B,P,Q,R=scalar_jet(z[:,1],v[:,1],w[:,1],dw[:,1],p['sigma'][:,1],1)
    return (stack(A,B),np.stack((U,P,P*A.conj()+B*U.conj()),-1),
        np.stack((V,Q,Q*A.conj()+B*V.conj()),-1),
        np.stack((W,R,R*A.conj()+Q*U.conj()+P*V.conj()+B*W.conj()),-1))
def noise_field(p,z,q):
    # Four real quadratures plus two clock columns; the second clock column is unused for shared clocks.
    xi=q[:,:2]+1j*q[:,2:4]
    beta=vec(q[:,4],np.where(p['shared'],q[:,4],q[:,5]))*p['clock'][:,None]*K
    return np.sqrt(p['gamma']*p['force'])*xi+1j*beta*z,1j*beta
def coefficient(p,z,q,base='step'):
    v,beta=noise_field(p,z,q)
    w=N(z,p)
    dw=DN(z,p,v)
    if base=='linear':
        # [B,N]F = DF (DN B - DB N)
        return jets(z,p,v,w,dw-beta*w)[-1]-jets(z,p,v,w,0.*v)[-1]
    return jets(z,p,v,w,dw)[-1]
def cell(p,rng,eps,steps=32):
    """Couple the same simulator innovations to the per-period isotropic residual.
    Output (white residual before clock, total rotation, six standardized directions).
    """
    n=len(p['q']);dt=eps/steps
    nu=K*2*np.pi/steps+p['delta'][:,None]*np.array([0.,dt])
    beta=p['clock'][:,None]*K*np.sqrt(dt)
    d=np.exp(-dt*p['gamma']);d2=d*d
    amp=np.sqrt(p['force']*(1-d2))
    rx,ry,xx,xy,yy,theta=np.zeros((6,n,2))
    table=np.exp(-2j*np.pi*np.arange(steps)[:,None]*K/steps)*(-1j*np.sqrt(2./steps))
    xi=np.zeros((n,2),complex);clk=np.zeros((n,2))
    for j in range(steps):
        u=rng.standard_normal((n,4))
        xi+=table[j]*u[:,:2];clk+=u[:,2:]/np.sqrt(steps)
        u[p['shared'],3]=u[p['shared'],2]
        x=-amp*np.sin(theta);y=-amp*np.cos(theta)
        rx=d*rx+x*u[:,:2];ry=d*ry+y*u[:,:2]
        xx=d2*xx+x*x;xy=d2*xy+x*y;yy=d2*yy+y*y
        theta+=nu+beta*u[:,2:]
    noise=whiten(rx,ry,xx,xy,yy,(xx+yy)*.5)
    return noise,np.exp(1j*theta),np.column_stack((xi.real,xi.imag,clk))
def skeleton(p,z,eps,base):
    if base=='linear':
        return z*np.exp(eps*(-p['gamma']+1j*p['delta'][:,None]*np.array([0.,1.])))
    if base=='step':return orbit(p,z,eps,grid=(1,))[:,0]
    return trajectory(p,z,steps=int(base),eps=eps,grid=(1,))[:,0]
def true_path(p,seed,eps,grid=GRID):
    return gen.simulate(p,seed,eps=eps,frames=max(grid)+1)[:,grid]
def old_shift(p,seed,eps=.06,grid=GRID,base='step',measurement=None,practical=False,*,extras=False,reflected=False):
    """Equivalent to old per-period method. If measurement is None, use Rao-Blackwellization.
    Also produces the analytic bridge, and optional symmetrized continuation controls.
    """
    assert tuple(sorted(set(grid)))==tuple(grid) and min(grid)>0
    z=init(p);n=len(z)
    s=z.copy()
    shift=np.zeros((n,len(grid),3),complex)
    bridge=np.zeros_like(shift)
    partner=np.zeros_like(shift)
    paired=np.zeros_like(shift)
    measured=np.zeros_like(shift)
    proxies=[]
    q=np.zeros((n,6))
    angles=np.exp(1j*p['delta'][:,None]*np.array([0.,eps]))
    linear=np.exp(-p['gamma']*eps)*angles
    rng=np.random.default_rng(seed)
    start=0;stop=grid[0]
    for j in range(1,max(grid)+1):
        noise,rot,chi=cell(p,rng,eps)
        if reflected:noise,rot,chi=-noise,angles**2*rot.conj(),-chi
        mirror=start+1+stop-j
        # A standardized time contrast inside each inter-query block.
        q+=((start+1+stop)*.5-j)*chi
        if j==stop:
            k=grid.index(j)
            bridge[:,k]=eps**1.5*coefficient(p,z,q,base)
            start=j
            if k+1<len(grid):stop=grid[k+1]
        m=skeleton(p,s,eps,base)
        next_=(m/angles+noise)*rot
        if j in grid:proxies.append(next_.copy())
        if practical:
            other=(m/angles-noise)*(angles**2*rot.conj())
            cache={}
            def anti(r):
                if not r:return 0.
                if r not in cache:
                    v=moment(p,next_,r,eps,True)-moment(p,next_,r,eps)
                    w=moment(p,other,r,eps,True)-moment(p,other,r,eps)
                    cache[r]=.5*(v-w)
                return cache[r]
        for k,h in enumerate(grid):
            r=h-j
            if r<0:continue
            before=moment(p,m/linear,r+1,eps)
            after=moment(p,next_,r,eps) if (r or measurement is None) else labels(next_+measurement[:,k])
            shift[:,k]+=before-after
            if practical:
                partner[:,k]+=anti(r)
                if extras:paired[:,k]+=.5*(anti(r)-anti(h-mirror))
        s=next_
    if extras:return shift,bridge,partner,q,paired,np.stack(proxies,axis=1)
    return shift,bridge,partner,q
def evaluate(p,seed,eps=.06,grid=GRID,base='step',practical=False,measurement=None):
    z=true_path(p,seed,eps,grid)
    y=F(z,p['sigma'][:,None,:]) if measurement is None else labels(z+measurement)
    shift,b,a,q=old_shift(p,seed,eps,grid,base,measurement,practical)
    return dict(raw=y,old=y+shift,bridge=b,anti=a,q=q)
