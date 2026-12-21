"""Positive quadrature rules for latent phase paths with exact velocity removal."""
from rotorx_tangent import *
from scipy.stats import qmc
from scipy.special import ndtri
from scipy.linalg import hadamard
@lru_cache(None)
def covariance(t,kind):
    a=np.r_[I,t].astype(float)
    if kind=='integrated':
        v=np.minimum(a[:,None],a);w=np.maximum(a[:,None],a)
        return v*v*(3.*w-v)/6.
    if kind=='average':
        return np.minimum(a[:,None],a)+.5-np.eye(len(a))/6.
    if kind=='bridge':
        return kernel(t,'brown')-kernel(t,'speed')
    return kernel(t,kind)
def modes(k):
    val,vec=np.linalg.eigh(k)
    if val.min()<-1.e-8:raise ArithmeticError(val)
    j=np.flatnonzero(val>max(1.e-12,val.max()*1.e-11))[::-1]
    if len(j)==0:return np.empty((len(k),0))
    v=vec[:,j]
    # Give every mode a fixed sign when the eigenvalues are distinct.
    sign=np.sign(v[np.argmax(abs(v),axis=0),np.arange(len(j))])
    return v*(sign*np.sqrt(val[j]))
@lru_cache(None)
def decompose(t,kind,c,remove=True):
    if not -1.<=c<=1.:raise ValueError(c)
    a=np.r_[I,t].astype(float);v=a-a.mean()
    P=np.eye(len(a))-1./len(a)
    g=covariance(t,kind)
    g=P@g@P
    if not remove or kind in ('bridge','bend','offset'):
        slope=0.
    elif kind=='brown':slope=1./t
    else:
        # Largest slope variance whose removal preserves nonnegativity.
        inv=np.linalg.pinv(g,rcond=1.e-11,hermitian=True)
        if np.linalg.norm(g@(inv@v)-v)>1.e-7:slope=0.
        else:slope=1./(v@inv@v)
    common=.5*(1.+c);relative=.5*(1.-c)
    a0=modes(common*(g-slope*np.outer(v,v)))
    a1=modes(relative*g)
    x=np.column_stack([a0,a1]);y=np.column_stack([a0,-a1])
    velocity=common*slope
    dy=velocity*np.outer(v,v)
    err=max(abs(x@x.T+dy-g).max(),abs(y@y.T+dy-g).max(),abs(x@y.T+dy-c*g).max())
    if err>1.e-8:raise ArithmeticError((kind,c,err))
    return x,y,velocity
@lru_cache(None)
def orthogonal(d,half,seed):
    if half<d or half&(half-1):raise ValueError((d,half))
    u=qmc.Sobol(d,scramble=True,seed=seed).random_base2(int(np.log2(half)))
    y=ndtri(np.clip(u,1.e-12,1.-1.e-12))
    q,r=np.linalg.qr(y)
    v=q*np.sign(np.diag(r))*np.sqrt(half)
    return np.vstack([v,-v]),np.full(2*half,1./(2*half))
def signs(d):
    # The products of any two distinct selected columns are mutually
    # orthogonal, so the sign marginal moments agree through degree four.
    for size in (2,4,8,16,32,64,128,256,512,1024):
        chosen=[0];pairs=set()
        for i in range(1,size):
            add={j^i for j in chosen}
            if not add & pairs:chosen.append(i);pairs|=add
            if len(chosen)>=d:break
        if len(chosen)>=d:
            v=hadamard(size,dtype=float)[:,chosen[:d]]
            return np.vstack([v,-v])
    raise ValueError(d)
@lru_cache(None)
def fifth(d):
    # A positive Gaussian degree-five cubature rule, exact for all monomials
    # of degree <= 5, even for a strongly anisotropic covariance.
    if d==0:return np.empty((1,0)),np.ones(1)
    v=signs(d)
    eye=np.eye(d)
    points=np.vstack([np.zeros((1,d)),np.sqrt(d+2.)*np.vstack([eye,-eye]),np.sqrt((d+2.)/d)*v])
    weights=np.r_[2./(d+2.),np.full(2*d,1./(d+2.)**2),np.full(len(v),d*d/((d+2.)**2*len(v)))]
    return points,weights
def rule(d,half,seed):
    if d==0:return np.empty((1,0)),np.ones(1)
    if half==0:return fifth(d)
    return orthogonal(d,half,seed)
@lru_cache(None)
def nodes(t,m,kind,c,half=32,seed=2300840000,remove=True):
    x,y,v=decompose(t,kind,c,remove)
    z,w=rule(x.shape[1],half,seed)
    assert np.min(w)>0 and abs(w.sum()-1.)<1.e-12
    return z@x.T,m*(z@y.T),w,v
def check():
    rows=[]
    for gap in HORIZONS:
        t=H-1+gap
        for name in ('brown','jitter','integrated','average','bridge','bend','speed'):
            for c in (-1.,0.,1.):
                a,b,v=decompose(t,name,c)
                d=a.shape[1]
                h=32
                x,y,w,var=nodes(t,2,name,c,h)
                err=max(abs((x.T*w)@x-a@a.T).max(),abs((x.T*w)@y/2.-a@b.T).max())
                if err>1.e-8:raise ArithmeticError
                rows.append(dict(gap=gap,kind=name,correlation=c,d=d,velocity=v,covariance_error=err))
    write('path_nodes',rows)
    rows=[]
    for d in (1,3,11,12,23):
        z,w=fifth(d)
        pairs=np.array([[i,j]for i in range(d)for j in range(i,d)])
        a,b=pairs.T
        v=z[:,a]*z[:,b]
        p=np.eye(d)
        E=np.outer(p[a,b],p[a,b])+p[a[:,None],a]*p[b[:,None],b]+p[a[:,None],b]*p[b[:,None],a]
        err=max(abs(w.sum()-1.),abs((v.T*w)@v-E).max(),abs((z.T*w)@z-p).max())
        if err>1.e-10:raise ArithmeticError((d,err))
        rows.append(dict(d=d,n=len(w),moment_error=err))
    write('path_rule',rows)
    print('Gaussian cubature',rows)
if __name__=='__main__':check()
