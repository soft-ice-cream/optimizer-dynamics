"""Simulation from the printed ICML 2018 NRI equations, plus a strong non-learned inverse.
Order of nodes in sin(phi_i - phi_j) follows supplementary B.3, not an inferred code convention.
"""
from common import *
from functools import lru_cache
try:
    from numba import njit
except ImportError:
    def njit(*args,**kwargs):return lambda f:f

@njit(cache=True)
def _step(f,w,a,out,s,c):
    N=len(f)
    for i in range(N):
        s[i]=np.sin(f[i]);c[i]=np.cos(f[i]);out[i]=w[i]
    for i in range(N):
        for j in range(i):
            k=a[i,j]
            if k!=0.:
                z=k*(s[i]*c[j]-s[j]*c[i])
                out[i]+=z;out[j]-=z

@njit(cache=True)
def _ode(u,w,a,frames,nsub,h):
    m,N=u.shape
    y=np.empty((m,N,frames))
    r=np.empty_like(y)
    buf=np.empty((8,N))
    g,b,d,e,f,z,s,c=buf[0],buf[1],buf[2],buf[3],buf[4],buf[5],buf[6],buf[7]
    for batch in range(m):
        F=u[batch];W=w[batch];A=a[batch]
        for i in range(N):f[i]=F[i]
        for l in range((frames-1)*nsub+1):
            _step(f,W,A,g,s,c)
            if l%nsub==0:
                for i in range(N):
                    y[batch,i,l//nsub]=f[i]
                    r[batch,i,l//nsub]=g[i]
            if l==(frames-1)*nsub:break
            for i in range(N):z[i]=f[i]+h*.5*g[i]
            _step(z,W,A,b,s,c)
            for i in range(N):z[i]=f[i]+h*.5*b[i]
            _step(z,W,A,d,s,c)
            for i in range(N):z[i]=f[i]+h*d[i]
            _step(z,W,A,e,s,c)
            for i in range(N):f[i]+=h/6.*(g[i]+2*b[i]+2*d[i]+e[i])
    return y,r
def given(m,N,seed,p=.5):
    g=np.random.default_rng(seed)
    ph=g.uniform(0.,2*np.pi,(m,N))
    w=g.uniform(1.,10.,(m,N))
    i,j=np.triu_indices(N,1)
    a=np.zeros((m,N,N))
    a[:,i,j]=a[:,j,i]=g.random((m,len(i)))<p
    return ph,w,a
def ode(u,w,a,frames=49,dt=.1,substeps=10):
    u,w,a=(np.ascontiguousarray(s,dtype=float) for s in (u,w,a))
    if u.ndim!=2 or u.shape!=w.shape or a.shape!=(*u.shape,u.shape[1]):
        raise ValueError('Expected initial phases and rates [batch,node], adjacency [batch,node,node].')
    if frames<2 or substeps<1 or dt<=0 or not all(np.isfinite(v).all() for v in (u,w,a)):
        raise ValueError('Require finite inputs, positive time steps and two or more observations.')
    if not np.allclose(a,a.swapaxes(-2,-1)):raise ValueError('The NRI print model has symmetric interactions.')
    return _ode(u,w,a,int(frames),int(substeps),dt/substeps)
@lru_cache(None)
def integration(T,k):
    if not 2<=k<=T:raise ValueError('Interpolation order must be between 2 and sample count.')
    h=np.zeros((T-1,T))
    target=1./np.arange(1,k+1)
    for i in range(T-1):
        start=min(max(i-(k-2)//2,0),T-k)
        x=np.arange(k)+start-i
        V=np.vander(x,k,increasing=True).T
        h[i,start:start+k]=np.linalg.solve(V,target)
    return .1*np.vstack([np.zeros((1,T)),np.cumsum(h,axis=0)])
def phase_fit(s,r,rule=6):
    """Given sin(phi) and a velocity time series only, estimate the unobserved phase origin."""
    if s.shape!=r.shape:raise ValueError('Shape mismatch.')
    if rule=='fd':z=.1*np.cumsum(r,axis=-1)-.1*r
    else:z=r@integration(r.shape[-1],rule).T
    c=np.cos(z);d=np.sin(z)
    m=lambda x:x.mean(-1)
    p,q,b,u,v=m(c*c),m(d*d),m(c*d),m(c*s),m(d*s)
    f=np.arctan2(u*q-b*v,v*p-b*u)
    return f[...,None]+z
@lru_cache(None)
def algebra(n):
    i,j=np.triu_indices(n,1)
    D=np.eye(n)[i]-np.eye(n)[j]
    return i,j,D,D@D.T
def design(ph):
    i,j,_,_=algebra(ph.shape[1])
    return np.sin(ph[:,i]-ph[:,j])
def invert(ph,r,w,lam=1.,ridge=.001,as_diff=False):
    """Fit the symmetric edge coefficients jointly using the incidence matrix."""
    if lam==0:raise ValueError('No edges can be estimated at zero coupling.')
    i,j,D,J=algebra(ph.shape[1])
    y=(r-w[...,None])/lam
    X=design(ph)
    if as_diff:
        y=y[:,:,:-1]
        X=.5*(X[:,:,:-1]+X[:,:,1:])
    q=np.sum(X*(y[:,i]-y[:,j]),axis=-1)
    K=(X@X.swapaxes(-2,-1))*J
    return np.linalg.solve(K+ridge*np.eye(len(i)),(q+.5*ridge)[...,None])[...,0]
def vector(a):
    i,j=np.triu_indices(a.shape[1],1)
    return a[:,i,j]
def verify():
    u,w,a=given(16,5,1130000000)
    y,r=ode(u,w,a)
    def rhs(t):
        return w+np.sum(a*np.sin(t[:,:,None]-t[:,None,:]),axis=2)
    z=[u];h=.01
    for j in range(480):
        v=z[-1]
        b=rhs(v);c=rhs(v+.5*h*b);d=rhs(v+.5*h*c);e=rhs(v+h*d)
        z.append(v+h*(b+2*c+2*d+e)/6.)
    x=np.stack(z[::10],-1)
    cases=dict(rk=abs(x-y).max(),frequency=abs(np.stack([rhs(t) for t in z[::10]],-1)-r).max())
    theta,rate=ode(u,w,0*a)
    cases['free']=abs(theta-u[...,None]-.1*w[...,None]*np.arange(49)).max()
    cases['integration']=abs(phase_fit(np.sin(theta),rate,6)-theta)
    cases['integration']=abs(np.exp(1j*cases['integration'])-1).max()
    cases['fd']=abs(np.exp(1j*(phase_fit(np.sin(y[:,:,:-1]),np.diff(y,axis=2)*10,'fd')-y[:,:,:-1]))-1).max()
    cases['edge_oracle']=abs(invert(y,r,w,ridge=0)-vector(a)).max()
    _,_,D,J=algebra(5)
    F=design(y)[:,:,:,None]*D[None,:,None,:]
    H=F.reshape(len(w),F.shape[1],-1)
    v=(r-w[...,None]).swapaxes(-2,-1).reshape(len(w),-1)
    cases['design']=abs(H.swapaxes(1,2)@vector(a)[...,None]-v[...,None]).max()
    assert max(cases.values())<1.e-7
    record('kuramoto_check',cases)
    print(cases,flush=True)
def experiment():
    rows=[];summary=[]
    for idx,n in enumerate([5,10]):
        start=time.perf_counter()
        out={}
        for k in range(40):
            seed=1130100000+100000*idx+100*k
            u,w,a=given(250,n,seed)
            ph,v=ode(u,w,a,frames=50)
            y=ph[:,:,:-1]
            target=vector(a)
            obs=np.sin(y)
            for rule in (2,6,'fd'):
                r=np.diff(ph,axis=2)*10 if rule=='fd' else v[:,:,:-1]
                p=phase_fit(obs,r,rule)
                b=invert(p,r,w,as_diff=rule=='fd')
                err=np.abs(np.exp(1j*(p-y))-1)
                diff=((b>.5)!=target).sum(1)
                out.setdefault(str(rule),[]).append(np.column_stack([diff,err.mean((1,2)),err.max((1,2))]))
        for rule,values in out.items():
            d=np.concatenate(values)
            e=n*(n-1)//2
            m,l,h=ci(1.-d[:,0]/e)
            summary.append(dict(N=n,method=rule,graphs=len(d),edges=e,errors=int(d[:,0].sum()),
                       accuracy=m,low=l,high=h,perfect=(d[:,0]==0).mean(),phase_abs=d[:,1].mean(),
                       max_phase=np.max(d[:,2]),first_frame=0,frames=49))
            print(summary[-1],flush=True)
        np.savez_compressed(ROOT/f'kuramoto_{n}.npz',**{k:np.concatenate(v) for k,v in out.items()})
        print(n,time.perf_counter()-start,flush=True)
    save('kuramoto_reconstruction',summary)
if __name__=='__main__':verify();experiment()
