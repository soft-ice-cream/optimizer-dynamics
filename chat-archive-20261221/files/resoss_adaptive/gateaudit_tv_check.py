"""Algebraic and Gauss-Hermite tests of the deterministic bound formulas."""
from common import np, save
from gateaudit_tv import unpack, midpoint, mv, I, quad, dot, log_affine_scale, displacement, components
from gateaudit_tv_uniform import worst
from gateaudit_tv_sim import SEED
from gateaudit_density import reference
from itertools import product


def S(T,z):
    c = np.einsum('nijk,nai,naj,nak->na',T,z,z,z)
    b = sum(np.einsum(eq,T,z) for eq in ('njji,nai->na','njij,nai->na','nijj,nai->na'))
    return (c-b)/6.


def check(j,sd):
    n = 14
    seed = SEED+7100+j
    g = np.random.default_rng(seed)
    f = g.normal(0.,.22,(n,38))
    q = f+sd*g.normal(size=f.shape)
    E,u,W,T = unpack(f)
    Ep,up,Z,Tp = unpack(q)
    D = Z@np.linalg.inv(W)
    c = mv(Z,E-Ep)+mv(D,u)-up
    X,Y = midpoint(T,Tp,D,c)
    # Independent moment identity by direct product Gaussian cubature.
    a,w = np.polynomial.hermite_e.hermegauss(4)
    idx = np.array(list(product(range(4),repeat=4)))
    x,z = a[idx],np.prod(w[idx]/np.sqrt(2.*np.pi),axis=1)
    J = np.linalg.inv(.5*(I+D.transpose(0,2,1)@D))
    center = -.5*mv(J@D.transpose(0,2,1),c)
    L = np.linalg.cholesky(J)
    src = np.einsum('nij,aj->nai',L,x)+center[:,None]
    dst = np.einsum('nij,naj->nai',D,src)+c[:,None]
    s,t = S(T,src),S(Tp,dst)
    diff = abs(quad(X-Y)-(np.square(s-t)@z))
    cross = abs(dot(X,Y)-((s*t)@z))
    gram = max(np.max(diff/(1.+quad(X-Y))),np.max(cross/(1.+abs(dot(X,Y)))))
    # Direct Gaussian determinant formula for the affinity and a symmetry check.
    loga = log_affine_scale(D)-displacement(c,D)
    b = (np.square(c).sum(1)-2.*np.einsum('ni,nij,nj->n',center,
             np.linalg.inv(J),center))*.25
    logdet = .5*(np.linalg.slogdet(D)[1]+np.linalg.slogdet(J)[1])-b
    affinity = np.max(abs(loga-logdet))
    H,V,*_ = components(f,q)
    Hr,Vr,*_ = components(q,f)
    exact = [0,1,5,6,7]
    symmetry = np.max(abs(H[:,exact]-Hr[:,exact]))
    # Check identical fields produce zero in every metric.
    H0,V0,*_ = components(f,f)
    assert np.max(abs(H0))+np.max(abs(V0))==0.
    # Deterministic check on seven fixed, non-fitted evaluation points.
    h = np.array([.1,.25,.5,1.,2.,3.,8.])
    y = h[:,None]*np.array([-.4,.8,.5,-.7])
    def values(E,u,W,T):
        x = np.einsum('nij,naj->nai',W,y[None]-E[:,None])
        return np.exp(reference(x,u,T)+np.linalg.slogdet(W)[1][:,None,None]-2.*np.log(2.*np.pi))
    r,v = values(E,u,W,T),values(Ep,up,Z,Tp)
    prior = np.array([.1,.1,.2,.2,.1,.1,.1,.1])
    guard = 6./(16.*np.pi**2)*(1.+np.square(y).sum(1)/4.)**(-4)
    real = lambda p: np.log((1.-1.e-4)*(p@prior)+1.e-4*guard)
    pointwise = np.max(abs(real(r)-real(v)),1)
    bound = worst(f[:,None],q[:,None],np.repeat(prior[None],n,0),np.ones(1))
    assert max(gram,affinity,symmetry)<1.e-11
    assert (pointwise<=bound).all()
    return dict(sd=sd,seed=seed,n=n,chaos=gram,affinity=affinity,symmetry=symmetry,
                max_uniform_fraction=np.max(pointwise/bound))


if __name__=='__main__':
    rows = [check(i,h)for i,h in enumerate((.001,.01,.1,.3,.6))]
    for r in rows:print(r)
    save('gateaudit_tv_check',rows)
