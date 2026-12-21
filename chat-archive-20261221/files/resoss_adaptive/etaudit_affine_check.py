"""Independent finite differences and conditional-label identities for etaudit_affine."""
from etaudit_affine import (
    AMP, SEED, S, D, Block, build, dense, draws, local_model, native, optimal, parameters, real,
    green_control, finite_control, objective, np, save, simulate, green_pair, cmplx)
from ends_feedback import bundle
from ends_transport import prep, initial
from etaudit_transport import pack
from scipy.special import roots_hermitenorm


def posterior_information(J, a=AMP):
    # Sign-conditional mean of the label equals the label's second moment.
    t, w = roots_hermitenorm(256)
    I = a*a*J
    h = I+np.sqrt(I)*t
    return np.dot(w, np.tanh(h))/np.sqrt(2.*np.pi), (
        np.log(2.)-np.dot(w, np.logaddexp(0., -2.*h))/np.sqrt(2.*np.pi))


def tangent_test(d, m, tau, shared, x0, f, L, base, rng):
    K = len(base)//D
    v = rng.normal(size=len(L[0]))
    v /= np.sqrt(K)
    r = v.reshape(1, K, 3 if shared else 4, S)
    u = np.repeat(r[:, :, 2:], 2, axis=2) if shared else r[:, :, 2:]
    def y(t):
        x = (d[0]-1j*d[1])/np.sqrt(2.)+t*cmplx(x0)[None]
        data = (np.sqrt(2.)*x.real, -np.sqrt(2.)*x.imag)+d[2:7]+(t*r[:, :, :2], t*u, d[9]*0.)
        return real(simulate(data, m, t, tau)[0]/d[6][:, None, :])
    h = 3.e-4
    ref = f+L@v
    finite = (8.*(y(h)-y(-h))-(y(2*h)-y(-2*h)))/(12.*h)
    return np.max(abs(base-y(0.))), np.linalg.norm(ref-finite)/(1.+np.linalg.norm(ref))


def oracle_test(f, L, u, rng, amp):
    V = np.eye(len(f))+L@L.T
    q = np.linalg.solve(V, f)
    exact = L.T@q
    opt = f@q
    res = f-L@u
    delta = np.sum(u*u)+res@res-opt
    z = rng.normal(size=(len(u), 16))
    e = rng.normal(size=(len(f), 16))
    sign = np.r_[np.ones(8), -np.ones(8)]
    # Natural and common innovations.
    W = z+amp*np.outer(u, sign)
    y = L@z+e+amp*np.outer(f, sign)
    aug = amp*(u@W + res@(y-L@W))
    obs = amp*(q@y)
    return dict(dense=np.linalg.norm(exact-u)/(1.+np.linalg.norm(u)), oracle_info=opt,
            energy_diff=abs(delta)/(1.+opt), half_logit=np.max(abs(aug-obs)/(1.+abs(obs))),
            label=np.max(abs(np.tanh(aug)-np.tanh(obs))))


def check_native_and_frozen():
    rows = []
    for m in (1, 2, 3):
        for K, tau in ((2, .012), (3, .72), (12, .03), (48, .72)):
            for shared in (0, 1):
                seed = SEED + 100000*m+1000*K+shared
                rng = np.random.default_rng(seed+500000)
                d = draws(1, K, m, seed, clock='shared' if shared else 'independent')
                p = prep(d, m, tau)
                sp = initial(p, AMP)[0][0]
                sn = initial(p, -AMP)[0][0]
                x0 = (sp+sn)/2.
                first = real((sp-sn)/(2.*AMP))
                pars = parameters(d, 0, m, tau, shared)
                for law in ('native', 'frozen'):
                    blocks, _, base = build(*pars, law)
                    f, L = dense(blocks, first)
                    u, v = optimal(blocks, first)
                    oracle = oracle_test(f, L, u.ravel(), rng, AMP)
                    repeated = e0 = fd = 0.
                    if law == 'frozen':
                        future = blocks[-1]
                        r = finite_control(future, first, K, blocks[0])
                        repeated = float(np.linalg.norm(r-u[0]))
                    else:
                        e0, fd = tangent_test(d, m, tau, shared, first, f, L, base, rng)
                    row = dict(seed=seed, m=m, K=K, tau=tau, shared=shared, law=law,
                               **oracle, repeated=repeated, mean_error=e0, fd=fd,
                               riccati=abs(v-oracle['oracle_info'])/(1.+v))
                    assert max(row[k] for k in ('dense','energy_diff','half_logit','label',
                           'repeated','mean_error','fd','riccati')) < 4.e-8, row
                    rows.append(row)
                # Test programmed microstep coefficients against the independent
                # impulse-to-demodulator matrices. The finite endpoints give
                # both the starting displacement and the coupled midpoint.
                model = local_model(pars, x0)
                for kind in ('average', 'exact', 'end'):
                    b = bundle(d, m, tau, rng, kind=kind, details=True, cap=0.)
                    test = pack(b['heat'][:, :1], b['clk'][:, :1], shared)[0]
                    ref = green_control(model, first, K, kind=kind)
                    err = np.linalg.norm(test-ref)/(1.+np.linalg.norm(test))
                    assert err < 1.e-10, (m, K, kind, err)
                    for row in rows[-2:]:
                        row['first_'+kind] = err
    save('etaudit_affine_check', rows)
    print('Affine', {k:max(r[k] for r in rows) for k in ('fd', 'dense', 'energy_diff', 'label',
                         'repeated', 'riccati', 'first_average', 'first_exact')}, flush=True)


def check_green():
    # Simulate the two independent sufficient Brownian coordinates in
    # each period: normalized endpoint and centered integral (bridge).
    rng = np.random.default_rng(SEED+900000)
    rows = []
    for K in (1, 2, 12, 48, 256, 2048):
        for i, mu in enumerate((0., 1.e-13, .001, .1, 1., 6., 30., 700.)):
            d, z = rng.normal(size=2)
            q = np.sqrt(mu)
            b = Block(np.ones((1, 1)), np.array([[q, 0.]]), np.ones((1, 1)),
                      q*np.array([[.5, 1./np.sqrt(12.)]]), np.array([z]), np.array([.5*z]))
            u = finite_control(b, np.array([d]), K)
            g, r = green_pair(mu, K, d, z)
            ref = q*np.array([.5*(g+r), (g-r)/np.sqrt(12.)])
            err = np.linalg.norm(u-ref)/(1.+np.linalg.norm(ref))
            row = dict(seed=SEED+900000, K=K, mu=mu, d=d, z=z, err=err)
            assert err < 1.e-9, row
            rows.append(row)
    save('etaudit_green_bridge', rows)
    print('Green', max(r['err'] for r in rows), flush=True)


def future_gap():
    # X is a future independent sign. Y = A S X + ell Z + sigma E.
    # Noncausal access to X is legal here since X is held fixed.
    rows = []
    for ell in (.25, 1., 4., 16., 64.):
        for sig in (1., .25):
            Jo = 1./(ell**2+sig**2)
            Jc = 1./sig**2
            JCmean, JCmut = posterior_information(Jc)
            JOmean, JOmut = posterior_information(Jo)
            rows.append(dict(ell=ell, sigma=sig, A=AMP, J_causal=Jc, J_offline=Jo,
                             J_ratio=Jc/Jo, label2_causal0=JCmean, label2_offline=JOmean,
                             label2_any_causal_lb=.5*JCmean, nats_causal0=JCmut,
                             nats_offline=JOmut, nats_any_causal_lb=.5*JCmut))
    save('etaudit_future_sign', rows)


if __name__ == '__main__':
    check_native_and_frozen()
    check_green()
    future_gap()
