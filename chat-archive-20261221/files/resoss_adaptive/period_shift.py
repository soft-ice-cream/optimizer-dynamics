"""Unbiased finite-microstep supervision via resonant clock translations.
All directions are functions of conditioning variables held fixed in the
change of variables. For shared clocks there is only one independent source.
"""
from period_core import *
@njit
def _starts(q0,p0,th,gam,det,nu,sig,eta,clk,err,m,tau):
    n,K=eta.shape[:2]
    z=np.empty((n,K+1,2),np.complex128)
    h=tau/(K*S)
    for i in range(n):
        for l in range(2):
            q=q0[i,l];p=p0[i,l]
            g=exp(-2*gam[i,l]*h)
            b=sqrt(th[i,l]*(1-g*g))
            omega=2*pi*(m if l else 1)/S+h*det[i,l]
            z[i,0,l]=complex(q,-p)/sqrt(2.)
            for k in range(K):
                for j in range(S):
                    angle=omega+sqrt(h)*nu[i,l]*clk[i,k,l,j]
                    c=cos(angle);s=sin(angle)
                    v=g*p+b*eta[i,k,l,j]
                    q,p=c*q+s*v,c*v-s*q
                z[i,k+1,l]=complex(q,-p)/sqrt(2.)
    return z
def starts(data,m,tau=TAU):
    return _starts(*data,m,tau)
def mask(data):
    # Under the generative prior identical continuous draws are common a.s.
    # Keep this mask fixed for any subsequent direction changes.
    return (data[8][:,:,0]==data[8][:,:,1]).all(axis=(1,2))
def drift(z,m):
    x,b=z.transpose(2,0,1)
    return 1j*2.**(-.5*(m+1))*np.stack([m*x.conj()**(m-1)*b,x**m],axis=-1)
def velocity(z,data,m,shared=None):
    if shared is None:shared=mask(data)
    if z.shape!=(len(data[0]),data[8].shape[1],2):raise ValueError('Period states required')
    r=drift(z,m)
    d=data[2]*data[3]
    a=1j*z*data[5][:,None,:]
    b=(r*a.conj()).real/d[:,None,:]
    p=abs(a)**2/d[:,None,:]
    v=b/(1.+p)
    v[shared]=b[shared].sum(-1,keepdims=True)/(1.+p[shared].sum(-1,keepdims=True))
    return v
def direction(z,data,m,tau=TAU,shared=None):
    v=velocity(z,data,m,shared=shared)*np.sqrt(tau/z.shape[1]/S)
    return np.broadcast_to(v[...,None],data[8].shape).copy()
def lagged(data,y,tau=TAU):
    """A strictly adapted preaverage. Initial state known only to teacher."""
    n,K=y.shape[:2]
    r=max(1,int(np.ceil(np.sqrt(K/tau))))
    s=np.zeros_like(y)
    s[:,0]=(data[0]-1j*data[1])/np.sqrt(2.)
    s[:,:r]=s[:,0:1]
    if r<K:
        cum=np.concatenate([np.zeros_like(y[:,0:1]),np.cumsum(y,axis=1)],axis=1)
        s[:,r:]=(cum[:,r:-1]-cum[:,:K-r])/r
    return s
def smooth(data,y,tau=TAU):
    """Two-sided thermal/phase preaverage using only teacher-visible variables.
    The kernel is the stationary random-walk Wiener kernel, renormalized
    at both ends. Its physical bandwidth tends to zero as sqrt(epsilon).
    """
    if not np.iscomplexobj(y) or y.shape!=(len(data[0]),data[8].shape[1],2):
        raise ValueError('Expected per-period two-mode complex observations')
    q,p,th,gam,_,nu,sig=data[:7]
    eps=tau/y.shape[1]
    var=eps*(2*gam*th+nu**2*(q*q+p*p)/2.)
    rho=np.exp(-np.arccosh(1.+var/(4.*sig*sig)))
    z=y.copy();w=np.ones_like(y.real)
    for i in range(1,y.shape[1]):
        z[:,i]+=rho*z[:,i-1];w[:,i]+=rho*w[:,i-1]
    a=np.zeros_like(q,dtype=complex);b=np.zeros_like(q)
    for i in range(y.shape[1]-1,-1,-1):
        z[:,i]+=a;w[:,i]+=b
        b=rho*(1.+b);a=rho*(a+y[:,i])
    return z/w
def clock_stats(data,v,shared=None):
    if shared is None:shared=mask(data)
    c=data[8]
    if c.shape!=v.shape or not np.isfinite(v).all():raise ValueError('Wrong direction')
    if np.any(v[shared,:,0]!=v[shared,:,1]):raise ValueError('Shared clocks have a single source')
    alpha=np.einsum('nkij,nkij->ni',v,c)
    var=np.einsum('nkij,nkij->ni',v,v)
    alpha[shared,1]=0.;var[shared,1]=0.
    return alpha.sum(1),var.sum(1)
def combine(raw,partials,clock,scale=1.):
    # raw includes either exact, or conditionally unbiased, second derivative.
    # partials are along the POSITIVE direction. Translate c -> c - theta v.
    ell,dd,de=partials.T
    a,b=clock
    e=raw[:,0];T=raw[:,1]
    q=a-ell
    f=e+scale*q
    t=T+2*scale*(q*e-de)+scale**2*(q*q+dd-b)
    return np.column_stack([f,t])
def global_parts(data,m,y,tau=TAU,z=None):
    import period_global_shift as gs
    v=direction(y if z is None else z,data,m,tau)
    parts=gs.directional(data,m,y,v,tau)
    return parts,clock_stats(data,v)
def block_parts(data,m,tau=TAU,z=None):
    import period_local_shift as ls
    if z is None:z=starts(data,m,tau)[:,:-1]
    v=direction(z,data,m,tau)
    parts=ls.directional(data,m,v,tau)
    return parts.sum(1),clock_stats(data,v)
def effective(data,m,tau=TAU):
    z=starts(data,m,tau)[:,:-1]
    r=drift(z,m)
    a=1j*z*data[5][:,None,:]
    d=data[2]*data[3]
    v=velocity(z,data,m)
    w=direction(z,data,m,tau)
    un=(abs(r)**2/d[:,None,:]).sum((1,2))*tau/z.shape[1]
    th=(abs(r-a*v)**2/d[:,None,:]).sum((1,2))*tau/z.shape[1]
    ac=clock_stats(data,w)[1]
    comp=(np.real((r-a*v)*r.conj())/d[:,None,:]).sum((1,2))*tau/z.shape[1]
    assert np.max(abs(comp-th-ac))<5.e-11
    assert np.all(comp<=un+5.e-11)
    return np.column_stack([un,comp,th,ac])
def predict(data,m,tau=TAU,method='global',scale=1.):
    if method in ('global','smooth','lagged'):
        import period_global_second as gen
        y=physical(data,m,tau,theta=0.)[0]
        base=gen.from_observations(data,m,y,tau)
        state={'smooth':smooth,'lagged':lagged}.get(method)
        parts=global_parts(data,m,y,tau,z=None if state is None else state(data,y,tau))
    elif method=='block':
        y,stat,_=physical(data,m,tau)
        base=stat[:,NAMES.index('hybrid')]
        parts=block_parts(data,m,tau)
    else:raise ValueError('Unknown method')
    return y,combine(base,*parts,scale=scale)
