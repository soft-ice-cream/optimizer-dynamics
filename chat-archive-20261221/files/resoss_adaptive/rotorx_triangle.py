"""Quadratic variation of lag coherence from a single imperfect measurement.

For 0<=a<L, a+L<H, the fourth moment Q_{a,L} is additive in the
two lag indices. The row-minus-column contrast therefore recovers a
latent lag attenuation up to an additive constant, without repeats.
"""
from rotorx_pair import P,H,gaussian,ar,char,unit
from rotorx_core import *
from functools import lru_cache
CELLS=tuple((a,L)for a in range(6)for L in range(a+1,H-a))
LAGS=tuple(range(1,6))
def indices(l):return tuple(range(l+1,H-l))
NULLS=tuple((l,k)for l in LAGS for k in indices(l)[:-1])
assert len(CELLS)==36 and len(NULLS)==20
def mixed_fourth(x):
    """Individual records, vector-valued, [n,H,p]."""
    n,h,p=x.shape
    if h!=H or not np.iscomplexobj(x)or not np.isfinite(x).all():raise ValueError
    g={};mat={}
    for k in range(h):
        f=x[:,k:];v=x[:,:h-k]
        g[k]=np.sum(f*v.conj(),axis=2)
        mat[k]=f.transpose(0,2,1)@v.conj()/(h-k)
    def entry(a,L,trim=0):
        d=h-a-L
        if 2*trim>=d:raise ValueError((a,L))
        j=slice(trim,d-trim)
        r=g[a][:,j]*g[a][:,L+trim:L+d-trim].conj()
        s=g[L][:,j]*g[L][:,a+trim:a+d-trim].conj()
        return .5*np.mean((r+s).real,axis=1)
    Q={k:entry(*k)for k in CELLS}
    for k in LAGS:Q[k,k]=entry(k,k)
    Q[0,0]=entry(0,0)
    J={}
    for l,k in ((1,2),(1,4),(2,3)):
        a=k-l;b=k+l
        J[l,k]=entry(a,b,l)-.5*(entry(a,a,2*l)+entry(b,b))
    return mat,Q,J
def product(a,b):
    trace=lambda x:np.trace(x,axis1=-2,axis2=-1)
    return .5*(np.sum(a*b.conj(),axis=(-1,-2))+trace(a)*trace(b).conj()).real
def functionals(Q):
    # t[l,k] estimates A_l-2B_0 in every cell of the displayed triangle.
    t={(l,k):Q[l,k]-Q[0,l]-Q[0,k] for l in LAGS for k in indices(l)}
    g={l:np.column_stack([t[l,k]for k in indices(l)])for l in LAGS}
    controls=np.column_stack([t[l,k+1]-t[l,k]for l,k in NULLS])
    T={l:v.mean(1)for l,v in g.items()}
    G={l:T[l]-T[l+2]for l in (1,2,3)}
    return T,G,controls,t
def explicit_contrasts(Q,L,R):
    # Include every valid row and column, not just a=0.
    return np.column_stack([Q[a,R]-Q[a,L]+Q[L,k]-Q[R,k]
        for a in range(L)for k in indices(R)])
def fields(x):
    M,Q,J=mixed_fourth(x)
    T,G,z,t=functionals(Q)
    R=explicit_contrasts(Q,1,3)
    values=dict(main=G[1],clock=2.*J[1,2],raw=product(M[1],M[1])-product(M[3],M[3]),
          current=Q[0,3]-Q[0,1],one=R[:,0],uniform=R.mean(1))
    # Direct same-index self-substitution for the conventional cumulant.
    values['self']=values['raw']+values['current']
    return dict(values=values,controls=z,T=T,G=G,M=M,Q=Q,J=J,t=t)
def channel(x):
    n,h,p=x.shape
    d=fields(x.transpose(0,2,1).reshape(n*p,h,1))
    average=lambda r:r.reshape(n,p,*r.shape[1:]).mean(1)
    return average(d['values']['main']),average(d['controls'])
def pairs(x):
    if x.ndim!=4 or x.shape[1]!=2:raise ValueError('two records')
    n=len(x)
    d=fields(x.reshape(-1,H,x.shape[-1]))
    mean=lambda z:.5*(z[::2]+z[1::2])
    B={k:product(v[::2],v[1::2])for k,v in d['M'].items()}
    Q={k:mean(v)for k,v in d['Q'].items()}
    C={(a,l):B[a]+B[l]-v for (a,l),v in Q.items()}
    T={l:2.*B[0]+mean(v)for l,v in d['T'].items()}
    U={l:mean(v)for l,v in d['G'].items()}
    Z=mean(d['controls'])
    direct={l:np.mean([C[0,l]-C[l,k]+C[0,k]for k in indices(l)],axis=0)for l in LAGS}
    error=max(abs(direct[l]-T[l]).max()for l in LAGS)
    if error>1.e-9:raise ArithmeticError(('contrast error',error))
    w=np.column_stack([T[l]for l in range(1,4)])
    g=np.column_stack([U[l]for l in range(1,4)])
    levels=np.stack([w,g],axis=-1)
    controls=np.stack([np.zeros_like(Z),Z],axis=-1)
    clock=np.stack([T[1],U[1]],axis=-1)[:,None]
    # The following two raw moment models intentionally target an amplitude-
    # normalized observable that remains defined without covariance matching.
    return dict(triangle=clock,triangle_lags=levels,triangle_cv=np.concatenate([levels,controls],axis=1),
             power=np.stack([C[0,1],C[0,1]-C[0,3]],axis=-1)[:,None],
             static=np.stack([C[0,0],C[0,0]-C[2,2]],axis=-1)[:,None])
def controls(y,X,target=None,reg=.01):
    if target is None:target=np.zeros_like(y)
    U=X.T@X/len(X)
    v=X.T@(y-target)/len(X)
    ridge=reg*np.trace(U)/U.shape[0]
    return np.linalg.solve(U+np.eye(len(v))*max(ridge,1.e-14),v)
def crossfit(y,X,pilot=None,reg=.01):
    if y.ndim!=1 or X.ndim!=2 or len(X)!=len(y):raise ValueError
    out=np.zeros_like(y)
    parity=np.arange(len(y))%2
    for flag in (0,1):
        a=parity==flag
        t=None if pilot is None else pilot[~a]
        w=controls(y[~a],X[~a],t,reg)
        out[a]=y[a]-X[a]@w
    return out
@lru_cache(None)
def rank():
    """Check all estimable contrasts and the full null-space dimension."""
    m=len(CELLS)
    X=np.zeros((m,17))
    for i,(a,l)in enumerate(CELLS):
        X[i,a]=X[i,5+l]=1.
    indicator={k:t for k,t in zip(CELLS,np.eye(m))}
    T,G,C,t=functionals(indicator)
    K=np.column_stack([v for v in G.values()])
    expected=np.zeros((3,17))
    # Parameter order (B0,...,B5, B1-A1,...,B11-A11).
    for k in range(3):
        expected[k,k+1]=1.;expected[k,k+3]=-1.
        expected[k,k+6]=-1.;expected[k,k+8]=1.
    assert np.array_equal(C.T@X,np.zeros((20,17)))
    assert np.max(abs(K.T@X-expected))<1.e-14
    assert np.linalg.matrix_rank(C)==20 and np.linalg.matrix_rank(X)==16
    return X,C,K
if __name__=='__main__':print([a.shape for a in rank()])
