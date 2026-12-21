"""Audit cell masses, eight normalized densities, teacher labels and gate gradients."""
from common import np, ROOT, save
from gate_experts import SPEC, bank, scores, base_state, micro, physical, draws
from gate_discrete import categories, snap
from gate_fit import Config, weights
from gateaudit_mix import GROUPS
from gateaudit_jets import real
from skew_training import row as legacy_row
from scipy.special import logsumexp, softmax
from scipy.integrate import quad
import warnings
import itertools

START = 3182860000


def resolution(steps):
    x = np.linspace(-9., 9., steps+1)
    bounds = np.r_[-np.inf, -9.+(np.arange(steps)+.5)*18./steps, np.inf]
    pdf = lambda y: np.exp(-.5*y*y)/np.sqrt(2.*np.pi)
    p = np.array([quad(pdf, lo, hi, epsabs=1.e-27, epsrel=5.e-14)[0]
                  for lo, hi in zip(bounds, bounds[1:])])
    assert abs(p.sum()-1.) < 1.e-13
    return x, p


def scale(C, b, T):
    W = np.linalg.inv(np.linalg.cholesky(C))
    u = np.einsum('nab,nb->na', W,b)
    K = np.einsum('nijk,nai,nbj,nck->nabc', T,W,W,W, optimize=True)
    Z = -.5*np.linalg.slogdet(C)[1] - 2.*np.log(2.*np.pi)
    return W,u,K,Z


def reference(x, u, T):
    """Return all eight normalized log densities without the common -2 log 2pi."""
    r = x-u[:,None]
    q = np.square(x).sum(-1)
    z = np.square(r).sum(-1)
    # Compute the cubic contraction by explicitly subtracting every trace.
    def cubic(y):
        a = np.einsum('nijk,nri,nrj,nrk->nr',T,y,y,y)
        b = sum(np.einsum(eq,T,y) for eq in
                ('nijj,nri->nr','njij,nri->nr','njji,nri->nr'))
        return (a-b)/6.
    S = cubic(r)
    D = cubic(r/np.sqrt(.78))
    e = np.square(T).sum((1,2,3))[:,None]/6.
    odd = lambda v: np.log(2.)-np.logaddexp(0.,-2.*np.tanh(v))
    bias = np.eye(4)[None]+u[:,:,None]*u[:,None,:]
    mahal = np.einsum('nri,nri->nr',r,np.linalg.solve(bias,r.swapaxes(1,2)).swapaxes(1,2))
    return np.stack([-.5*q, -.5*z, -.5*z+odd(S),
                     -.5*z+np.log(.5*(1.+(1.+S)**2))-np.log1p(.5*e),
                     -.5*z/.78-2.*np.log(.78)+odd(D), -.5*q/4.-2.*np.log(4.),
                     np.log(6./4.)-4.*np.log1p(.25*q),
                     -.5*(mahal + np.linalg.slogdet(bias)[1][:,None])],-1)


def normal_audit(u, T):
    # Pull back every non-Student density by its own Gaussian envelope.
    # Hermite cubature integrates the polynomial exactly. For odd functions,
    # paired opposite abscissas make the quadrature sum exactly zero.
    x, w = np.polynomial.hermite_e.hermegauss(4)
    J = np.asarray(list(itertools.product(range(4), repeat=4)))
    G = x[J]
    a = np.prod(w[J]/np.sqrt(2.*np.pi),1)
    V = np.eye(4)
    zero = np.zeros(4)
    envelopes = [(zero,V), (u,V), (u,V), (u,V), (u,.78*V), (zero,4.*V),
                 None, (u,V+np.outer(u,u))]
    mass = []
    for i, p in enumerate(envelopes):
        if p is None:
            def radial(s):
                g = np.array([[[s,0.,0.,0.]]])
                logq = scores(g,u[None],T[None])[0,0,6] - 2.*np.log(2.*np.pi)
                return 2.*np.pi**2*s**3*np.exp(logq)
            mass.append(quad(radial,0.,np.inf,epsabs=1.e-13,epsrel=1.e-13)[0])
            continue
        b,C = p
        y = b + G@np.linalg.cholesky(C).T
        q = scores(y[None],u[None],T[None])[0,:,i]
        r = q + .5*np.square(G).sum(1) + .5*np.linalg.slogdet(C)[1]
        mass.append(a@np.exp(r))
    return np.array(mass)


def physical_reference(d,z,t,y,lam):
    E,C,b = base_state(z,t,d,lam)
    V,T = micro(z,t,d,lam)
    W,u,K,Z = scale(C,b,T)
    view = real((y[:,::2]+1j*y[:,1::2])*np.exp(-1j*lam[:,None]*d.freq))
    x = np.linalg.solve(np.linalg.cholesky(C), (view-E)[:,:,None])[:,:,0]
    val = reference(x[:,None],u,K)[:,0] + Z[:,None]
    return val,W,u,K,x


def evaluate_angles(k, cells, d, params, b, chosen):
    steps = cells-1
    s = np.sqrt(d.tau)*d.nu
    if s > 0.:
        lam, p = params
        lam = lam*s
    else:
        lam,p = np.zeros(1),np.ones(1)
    actual, logp = categories(d,steps)
    mass = np.max(abs(np.exp(logp)-p))
    error = np.max(abs(np.exp(logp)/p-1.))
    probe = np.r_[-100., -9., -8.142, -1.1, 0., 2.8, 9., 13.]*s
    nearest = lam[np.argmin(abs(probe[:,None]-lam),1)]
    assert np.max(abs(actual-lam)) < 1.e-12
    assert np.max(abs(nearest-snap(probe,d,steps))) < 1.e-12
    diff, rel, norm = 0.,0.,0.
    for index in chosen:
        row = b['X'][index]
        z, t = row[[12,14]]+1j*row[[13,15]], row[16:18]
        zr, tr, yr = [np.tile(v,(len(lam),1)) for v in (z,t,b['Y'][index])]
        val, W, u, T, x = physical_reference(d,zr,tr,yr,lam)
        expected = logsumexp(val+np.log(p)[:,None],axis=0)
        pred = b['local' if cells == 321 else 'fine_local'][index]
        diff = max(diff,np.max(abs(expected-pred)))
        rel = max(rel,np.max(abs(expected-pred)/(1.+abs(expected))))
        if cells == 321:
            for j in np.unique([0,len(lam)//2,len(lam)-1,np.argmax(np.square(T).sum((1,2,3)))]):
                norm = max(norm,np.max(abs(normal_audit(u[j],T[j])-1.)))
    return dict(group=k,cells=len(lam),resolution=cells,checked=len(chosen),mass_abs=mass,
                mass_rel=error,max_log=diff,max_scaled=rel,norm=norm,integrated=int(cells==321))


def fixed_gate(z,offset,weights):
    # Parent optimizer maximizes this weighted complete-data loss minus
    # a label-independent regularizer. Its per-example logit derivative
    # is a weighted average of component responsibilities minus gate mass.
    fn = lambda logits: ((logsumexp(offset+logits[:,None],axis=2) @ weights)
                           - logsumexp(logits,axis=1))
    X = softmax(offset+z[:,None],axis=2)
    gradient = np.einsum('nrj,r->nj', X,weights)-softmax(z,axis=1)
    v = np.sin(np.arange(z.size)).reshape(z.shape)
    step = 2.e-5
    estimate = (fn(z+step*v)-fn(z-step*v))/(2.*step)
    return np.max(abs(estimate-(gradient*v).sum(1)))


def train(k, seed, d):
    # Recreate an independent small bank and compare the entire candidate
    # array, including the thermal-only antithetic record and the eight
    # independent normal draws. No neural optimizer is run.
    from coframe_system import conditions
    n = 20
    z,t = conditions(n,seed+1)
    a = bank(z,t,d,seed,special=True,rounding=320)
    e,c = draws(n,d,seed)
    obs = physical(z,t,e,c,d)
    s = np.sqrt(d.tau)*d.nu
    phase = np.linspace(-9.,9.,321)*s
    center = d.nu*np.sqrt(d.h)*c.sum((1,2))
    lam = phase[np.argmin(abs(center[:,None]-phase),1)]
    L,W,u,K,x = physical_reference(d,z,t,real(obs['end']),lam)
    anti = physical(z,t,-e,c,d,False)
    alt,_,_,_,xanti = physical_reference(d,z,t,real(anti['end']),lam)
    r = np.random.default_rng(seed+1000).normal(size=(n,8,4))
    base = np.stack([x,a['z0']+u,a['z1']+u,a['z2']+u,xanti],axis=1)
    data = np.concatenate([base,r+u[:,None]],axis=1)
    expected = reference(data,u,K)
    centered = expected-expected[:,:,1:2]
    deviation = np.max(abs(centered-a['local'])/(1.+abs(centered)))
    logits = np.cos(np.arange(n*8).reshape(n,8))
    errs = []
    for key in ('plain','anti','slow','full','linear'):
        w = weights(Config('local',key),13)
        assert w.sum() == 1.
        errs.append(fixed_gate(logits,a['local']-a['local'].max(-1,keepdims=True),w))
    return dict(group=k,seed=seed,scaled=deviation,gradient=max(errs),
                observed=np.max(abs((L-L[:,1:2])-a['local'][:,0])/(1.+abs(L-L[:,1:2]))),
                anti=np.max(abs((alt-alt[:,1:2])-a['local'][:,4])/(1.+abs(alt-alt[:,1:2]))),
                clock=np.max(abs(center-obs['phi'][:,-1])))


def main():
    setups = {i+1: resolution(i) for i in (320,640)}
    checks,training = [], []
    for j, k in enumerate(GROUPS):
        d = SPEC[k]
        with np.load(ROOT/'gateform_data'/f'test_{k}_00.npz',allow_pickle=False) as f:
            b = dict(X=f['b__X'],local=f['b__local'],fine_local=f['b__fine_local'],Y=f['Y'])
            shift = abs(b['local']-b['fine_local']).max(1)
            ix = np.unique([0,1,np.argmax(f['peak']),np.argmax(b['X'][:,28]),np.argmax(shift)])
        for n, params in setups.items():
            r = evaluate_angles(k,n,d,params,b,ix)
            checks.append(r)
            print('test',r,flush=True)
            assert max(r['mass_abs'],r['mass_rel'],r['max_scaled'],r['norm']) < 1.e-7
        row = train(k, START+100*j, d)
        training.append(row)
        print('train',row,flush=True)
        assert max(row[q] for q in ('scaled','gradient','observed','anti','clock')) < 1.e-7
    save('gateaudit_density',checks)
    save('gateaudit_training',training)
    from coframe_system import conditions
    z,t = conditions(2, START+3001)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        legacy_row(z,t,SPEC['O'],START+3002,check=True)
        print('Optional zero-clock check passes',flush=True)


if __name__ == '__main__':
    main()
