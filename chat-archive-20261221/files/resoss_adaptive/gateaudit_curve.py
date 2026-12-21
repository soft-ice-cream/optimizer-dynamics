"""Independent checks of the interpolated conditional density representation.

Uses two prescribed deterministic initial states. No learned models or pilot
selection. Rebuild 38 parameters by general matrix operations. Recover the
four-point interpolation weights by solving moment systems, explicitly expand
the symmetric cubic and evaluate each density with full tensor contractions.
"""
from common import np, save
from gateaudit_density import resolution, scale, reference
from gate_curve import DESIGN, encode_many, integrate, hermite, categories, knots, base_state, micro, slow_features
from gateaudit_mix import gate, protect
from curve_data import warped
from scipy.special import logsumexp
from itertools import combinations_with_replacement, permutations

LOWER = np.tril_indices(4)
CUBES = tuple(combinations_with_replacement(range(4),3))


def rotation(d,angles):
    r = np.zeros((len(angles),4,4))
    for j,q in enumerate((1,d.m)):
        c, s = np.cos(q*angles), np.sin(q*angles)
        r[:,2*j,2*j] = c
        r[:,2*j+1,2*j] = s
        r[:,2*j+1,2*j+1] = c
        r[:,2*j,2*j+1] = -s
    return r


def packed(d,z,t,p,lab):
    n, m = len(z),len(p)
    v = np.repeat(z,m,0)
    g = np.repeat(t,m,0)
    lam = np.tile(p,n)
    E,C,B = base_state(v,g,d,lam)
    V,T = micro(v,g,d,lam)
    assert np.max(abs(V-C)/(1.+abs(C))) < 1.e-7
    if lab:
        r = rotation(d,lam)
        E = np.einsum('nij,nj->ni',r,E)
        C = r@C@r.transpose(0,2,1)
        B = np.einsum('nij,nj->ni',r,B)
        T = np.einsum('nijk,nai,nbj,nck->nabc',T,r,r,r,optimize=True)
    W,u,K,Z = scale(C,B,T)
    W[:,np.arange(4),np.arange(4)] = np.log(np.diagonal(W,axis1=1,axis2=2))
    T = np.column_stack([K[:,a,b,c] for a,b,c in CUBES])
    return np.column_stack([E,u,W[:,LOWER[0],LOWER[1]],T]).reshape(n,m,38)


def solve_interpolation(p,q):
    k = min(4,len(p))
    x = np.clip(q,p[0],p[-1])
    base = np.clip((p[None,:]<=x[:,None]).sum(1)-2,0,len(p)-k)
    use = base[:,None]+np.arange(k)
    dt = (p[use]-x[:,None])/(p[1]-p[0] if k>1 else 1.)
    M = np.stack([dt**degree for degree in range(k)],axis=1)
    weights = np.linalg.inv(M)[:,:,0]
    assert abs(weights.sum(1)-1.).max()<1.e-12
    return use, weights


def reconstruct(d,features,y,angle,prob,lab):
    # Analytic positive inverse-Cholesky diagonal and full cubic expansion.
    n = len(angle)
    W = np.zeros((n,4,4))
    W[:,LOWER[0],LOWER[1]] = features[:,8:18]
    logdet = np.trace(W,axis1=1,axis2=2)
    W[:,np.arange(4),np.arange(4)] = np.exp(np.diagonal(W,axis1=1,axis2=2))
    assert np.isfinite(W).all() and np.linalg.slogdet(W)[0].min()==1.
    T = np.empty((n,4,4,4))
    T.fill(np.nan)
    for i,unique in enumerate(CUBES):
        for a,b,c in set(permutations(unique)):
            T[:,a,b,c] = features[:,18+i]
    assert np.isfinite(T).all()
    obs = y if lab else np.einsum('nij,i->nj',rotation(d,angle),y)
    x = np.einsum('nij,nj->ni',W,obs-features[:,:4])
    u = features[:,4:8]
    raw = reference(x[:,None],u,T)[:,0]
    return logsumexp(raw+(np.log(prob)+logdet-2.*np.log(2.*np.pi))[:,None],axis=0)


def check(k,base):
    d = DESIGN[k]
    s = d.nu*np.sqrt(d.tau)
    z = np.array([[1.05+.2j,.9-.3j],[1.315+.12j,.05-1.315j]])
    t = np.array([[.55,-.7],[.79,-.79]])
    y = np.array([[1.09,.11,.95,-.25],[1.12,.37,.58,-1.44]])
    rad, mass = base if d.nu else (np.zeros(1),np.ones(1))
    angle = s*rad
    prior = gate(slow_features(z,t,d)[2])
    score = lambda v: protect(logsumexp(v,b=prior,axis=1)[:,None],y)[:,0]
    plans = [('exact',321),('exact',1),('hermite',21),
             *[('interp',n) for n in (1,11,21,41,81,161)]]
    if d.nu:
        plans.append(('warped',21))
    results=[]
    exact = None
    for mode,m in plans:
        if mode=='exact':
            p,l = categories(d,m-1)
            q,prob = (angle,mass) if m>1 else (np.zeros(1),np.ones(1))
            assert np.allclose(p,q,rtol=1.e-14,atol=1.e-15) and abs(np.exp(l)-prob).max()<1.e-14
        elif mode=='hermite':
            p = hermite(d,m)[0]
            if d.nu:
                q,prob = np.polynomial.hermite_e.hermegauss(m)
                q = s*q
                prob /= np.sqrt(2.*np.pi)
            else:
                q,prob = np.zeros(1),np.ones(1)
            assert np.max(abs(p-q))<1.e-13
        else:
            p = warped(d,m) if mode=='warped' else knots(d,m,span=4.5)
            q,prob = angle,mass
        use,weights = solve_interpolation(p,q)
        for lab in (False, True):
            f = encode_many(z,t,d,p,lab,check=True)
            g = packed(d,z,t,p,lab)
            pack_gap = np.max(abs(f-g)/(1.+abs(g)))
            v = integrate(f,p,d,y,'interp' if mode=='warped' else mode,lab)
            vals = []
            for i in range(2):
                part = np.einsum('nki,nk->ni',g[i,use],weights)
                vals.append(reconstruct(d,part,y[i],q,prob,lab))
            vals = np.stack(vals)
            abs_err = np.max(abs(vals-v))
            scaled = np.max(abs(vals-v)/(1.+abs(vals)))
            if exact is None:
                assert mode=='exact' and m==321 and not lab
                exact = v
            distance = np.max(abs(v-exact))
            if mode=='exact' and m==321:
                assert distance<1.e-7
            assert max(pack_gap,scaled)<1.e-7,(k,m,lab,pack_gap,scaled)
            results.append(dict(group=k,mode=mode,lab=int(lab),requested=m,used=len(p),cells=len(q),
                        min_weight=weights.min(),sumabs=np.max(abs(weights).sum(1)),pack=pack_gap,
                        log_abs=abs_err,log_scaled=scaled,drift_from_321=distance,
                        protected_drift=np.max(abs(score(v)-score(exact)))))
    return results


def main():
    base = resolution(320)
    rows = []
    for k in 'INOQUV':
        r = check(k,base)
        rows.extend(r)
        print('checked',k,'max packed and scaled log',max(v['pack'] for v in r),
              max(v['log_scaled'] for v in r),flush=True)
    save('gateaudit_curve',rows)


if __name__=='__main__':
    main()
