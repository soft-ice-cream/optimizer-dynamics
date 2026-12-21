"""Post-hoc deterministic distribution bounds for the eight response experts.

No terminal observation enters bounds(). All matrix arguments are arrays
of shape (cases,angles,38) and use a common rotation for the same category.
The sharp formulas compare full fields. The coarse bounds need only the 161
central representatives and charge the omitted tail its entire mass. Results
are ordinary double-precision evaluations, not certified interval arithmetic.
"""
from common import np, ROOT, save
from gateaudit_mix import gate, GUARD
from gateaudit_curve import CUBES, LOWER
from gateaudit_high import coefficients
from gate_curve import DESIGN, encode_many, categories
from itertools import permutations
from math import sqrt, exp

OLD = 'IJKLMN'
GRIDS = (11,21,41,81,161)
I = np.eye(4)
SAT = 1.+np.tanh(1.)
CONST_NORMAL = 32.*exp(-2.)/3.
CONST_POLY = (2./3.)*256.*exp(-3.)*(1.+288.*exp(-3.)+12./exp(1.))


def dot(x,y):
    return np.einsum('ni,ni->n',x.reshape(len(x),-1),y.reshape(len(y),-1))


def quad(x):
    return dot(x,x)


def mv(A,x):
    return (A@x[:,:,None])[:,:,0]


def tp(A):
    return A.transpose(0,2,1)


def unpack(f):
    W = np.zeros((len(f),4,4))
    W[:,LOWER[0],LOWER[1]] = f[:,8:18]
    W[:,np.arange(4),np.arange(4)] = np.exp(np.diagonal(W,axis1=1,axis2=2))
    T = np.empty((len(f),4,4,4))
    for l,idx in enumerate(CUBES):
        for a,b,c in set(permutations(idx)):
            T[:,a,b,c] = f[:,18+l]
    return f[:,:4],f[:,4:8],W,T


def log_affine_scale(D):
    s = np.linalg.svd(D,compute_uv=False)
    assert s.min()>0.
    return -.5*np.log1p((s-1.)**2/(2.*s)).sum(1)


def displacement(c,D):
    return .25*dot(c,np.linalg.solve(I+D@tp(D),c[:,:,None])[:,:,0])


def chaos(T,L,m):
    # Orthogonal degree 0..3 coefficients of S_T(L z + m), scaled so that
    # their squared Euclidean norms add up to E[S_T(L z + m)^2].
    U = np.einsum('nijk,nip,njq,nkr->npqr',T,L,L,L,optimize=True)
    c = np.einsum('nijk,nk->nij',T,m)
    B = tp(L)@c@L
    M = L@tp(L)-I
    mm = m[:,:,None]*m[:,None,:]
    z = np.einsum('nijk,njk->ni',T,M+mm)
    l = .5*mv(tp(L),z)
    a = dot(c,mm+3.*M)/6.
    return np.column_stack((a,l,B.reshape(len(B),-1)/sqrt(2.),
                            U.reshape(len(U),-1)/sqrt(6.)))


def midpoint(T,Tp,D,c):
    A = np.linalg.inv(I+tp(D)@D)
    L = np.linalg.cholesky(2.*A)
    m = -mv(A@tp(D),c)
    P = chaos(T,L,m)
    Q = chaos(Tp,D@L,mv(D,m)+c)
    return P,Q


def gaussian_tv(h2):
    x = np.clip(h2,0.,1.)
    return np.sqrt(x*(2.-x))


def odd_bound(P,Q,base):
    # min(phi,psi) <= sqrt(phi psi). This permits integration with the
    # Gaussian product's normalized midpoint law.
    delta = np.sqrt(quad(P-Q))
    h2 = (np.sqrt(SAT*base)+sqrt(4./27.)*np.sqrt(1.-base)*delta)**2
    tv = SAT*gaussian_tv(base)+.5*(1.-base)*delta
    return h2,tv


def poly_bound(P,Q,h,hp,base):
    # Lifting the vector (1,1+S) gives a lower bound on affinity.
    z = (2.+P[:,0]+Q[:,0]+dot(P,Q))
    den = np.sqrt((2.+h)*(2.+hp))
    overlap = np.maximum(z,1.)/den
    return base+(1.-base)*(1.-overlap)


def ratio_bound(E,u,W,Winv):
    # Uniform upper bounds on endpoint densities relative to the *outer*
    # standard four-variate Student t density. Frobenius majorant for the
    # augmented affine matrix, no numerical integration.
    det = np.prod(np.diagonal(W,axis1=1,axis2=2),axis=1)
    b = mv(Winv,u)
    v = quad(Winv)
    def cap(center,norm2,scale):
        return det*(1.+.25*quad(center)+norm2)**4/scale
    g0 = cap(E,v,1.)
    g1 = cap(E+b,v,1.)
    g2 = cap(E+b,.78*v,.78**2)
    g3 = cap(E,4.*v,16.)
    g4 = cap(E+b,v+quad(b),np.sqrt(1.+quad(u)))
    return np.column_stack([CONST_NORMAL*g0,CONST_NORMAL*g1,SAT*CONST_NORMAL*g1,
               CONST_POLY*g1,SAT*CONST_NORMAL*g2,CONST_NORMAL*g3,g0,CONST_NORMAL*g4])


def components(f,g):
    E,u,W,T = unpack(f)
    Ep,up,Z,Tp = unpack(g)
    L = np.linalg.inv(W)
    D = Z@L
    b = mv(Z,E-Ep)
    c = b+mv(D,u)-up
    h,hp = quad(T)/6.,quad(Tp)/6.
    x = quad(D-I)+quad(b)
    e = x+quad(c)+quad(u-up)+quad(T-Tp)/(6.+quad(T))
    same = np.all(f==g,axis=1)
    e[same] = 0.
    x[same] = 0.
    k = log_affine_scale(D)
    rb = displacement(b,D)
    rc = displacement(c,D)
    base = -np.expm1(k-rc)
    small = -np.expm1(k-rc/.78)
    H = np.empty((len(e),8))
    H[:,0] = -np.expm1(k-rb)
    H[:,1] = base
    P,Q = midpoint(T,Tp,D,c)
    H[:,2],odd_tv = odd_bound(P,Q,base)
    H[:,3] = poly_bound(P,Q,h,hp,base)
    P,Q = midpoint(T,Tp,D,c/sqrt(.78))
    H[:,4],contract_tv = odd_bound(P,Q,small)
    H[:,5] = -np.expm1(k-rb/4.)
    H[:,6] = -np.expm1(k-2.*np.log1p(rb/2.))
    U = np.linalg.cholesky(I+u[:,:,None]*u[:,None,:])
    V = np.linalg.cholesky(I+up[:,:,None]*up[:,None,:])
    A = np.linalg.solve(V,D@U)
    a = np.linalg.solve(V,c[:,:,None])[:,:,0]
    H[:,7] = -np.expm1(log_affine_scale(A)-displacement(a,A))
    assert np.isfinite(H).all() and H.min()>-1.e-8
    H = np.clip(H,0.,1.)
    # Independent global majorants also prevent propagation of the
    # subtraction floor of the lifted polynomial affinity near equality.
    H[:,3] = np.minimum(H[:,3],81.*e)
    H = np.minimum(H,81.*(1.+h[:,None])*e[:,None])
    H[same] = 0.
    TV = gaussian_tv(H)
    TV[:,2] = np.minimum(TV[:,2],odd_tv)
    TV[:,4] = np.minimum(TV[:,4],contract_tv)
    return H,TV,e,x,h,ratio_bound(E,u,W,L)


def bounds(F,G,weights,prior,central=None,guard=GUARD):
    n,m,dim = F.shape
    assert G.shape==F.shape and dim==38 and weights.shape==(n,8)
    assert abs(np.sum(prior)-1.)<1.e-12 and np.min(prior)>=0.
    assert np.min(weights)>=0. and np.max(abs(weights.sum(1)-1.))<1.e-12
    assert 0.<guard<1.
    if central is None:
        central = np.ones(m,bool)
    tail = prior[~central].sum()
    core = prior*central
    H,TV,e,x,h,R = components(F.reshape(-1,38),G.reshape(-1,38))
    e,x,h = [v.reshape(n,m) for v in (e,x,h)]
    def cond(v):
        return np.einsum('nmj,nj->nm',v.reshape(n,m,8),weights)
    def capped(v):
        return np.minimum(v,1.)@core
    def central_bound(v):
        return (1.-guard)*(tail+capped(v))
    total_h = cond(H)
    total_tv = cond(TV)
    h2 = (1.-guard)*(total_h@prior)
    tv = np.minimum((1.-guard)*(total_tv@prior),gaussian_tv(h2))
    Rmax = 1.+(1.-guard)/guard*(cond(R)@prior)
    t = 1./np.sqrt(Rmax)
    coeff = (-np.log(t)-1.+t)/(1.-t)**2
    kl = np.minimum(np.log(Rmax),(2.+4.*coeff)*h2)
    log_abs = np.minimum(2.*tv+kl,(1.+np.log(Rmax)*Rmax/(Rmax-1.))*tv)
    out = dict(tv=tv,h2=h2,kl=kl,reference_abs=log_abs,log_ratio=np.log(Rmax),
               field=capped(np.sqrt(e)),square=capped(e),first=capped(np.sqrt(x)),
               central_tv=central_bound(total_tv),central_h2=central_bound(total_h),
               coarse_tv=central_bound(13.*np.sqrt((1.+h)*e)),
               coarse_h2=central_bound(81.*(1.+h)*e),
               omitted_tv=(1.-guard)*(total_tv@(prior*~central)),
               tail=np.full(n,tail),max_h=h[:,central].max(1))
    assert all(np.isfinite(v).all() for v in out.values())
    assert np.all(tv<=out['central_tv']+1.e-12) and np.all(h2<=out['central_h2']+1.e-12)
    assert np.all(out['central_tv']<=out['coarse_tv']+1.e-12)
    assert np.all(out['central_h2']<=out['coarse_h2']+1.e-12)
    return out


def predicted(F,m):
    # Independent barycentric weights with up to 12 points in each stencil.
    step = 160//(m-1)
    return coefficients(m,12)@F[:,80:241:step]


def old_data(k,ids):
    d = DESIGN[k]
    with np.load(ROOT/'curve_teacher_training'/f'{k}_00.npz',allow_pickle=False) as u:
        x = u['X'][ids]
        truth = u['H'][ids]
    z,t = x[:,12:16:2]+1j*x[:,13:16:2],x[:,16:18]
    angles,lp = categories(d)
    F = encode_many(z,t,d,angles)
    return F,gate(x),truth,angles,np.exp(lp)


def run():
    rows = []
    indices = np.arange(24)
    central = abs(np.arange(-160,161))<=80
    for k in OLD:
        # These are development inputs, never the new WXYZ evaluation set.
        for batch in np.split(indices,3):
            F,w,truth,angle,prior = old_data(k,batch)
            for step,m in enumerate(GRIDS):
                out = bounds(F,predicted(F,m),w,prior,central)
                label = np.column_stack([out[t] for t in ('field','square','first')])
                ref = truth[:,step] if step<4 else np.zeros_like(label)
                gap = abs(label-ref).max(1)
                assert gap.max()<1.e-8
                for j,i in enumerate(batch):
                    rows.append(dict(group=k,index=i,m=m,label_error=gap[j],
                                     **{name:v[j] for name,v in out.items()}))
        print('checked',k,'rows',len(rows),flush=True)
    save('gateaudit_tv_fields',rows)
    summary = []
    for m in GRIDS:
        block = [row for row in rows if row['m']==m]
        for key in ('tv','h2','kl','reference_abs','field','square','first','central_tv',
                    'central_h2','coarse_tv','coarse_h2','omitted_tv','tail','max_h','log_ratio','label_error'):
            x = np.array([r[key]for r in block])
            summary.append(dict(m=m,metric=key,mean=x.mean(),median=np.median(x),max=x.max(),
                                count=len(x),nontrivial=int((x<1.).sum())))
    save('gateaudit_tv_means',summary)


if __name__=='__main__':
    run()
