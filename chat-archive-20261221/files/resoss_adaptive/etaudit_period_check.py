"""Check the independent full-period solver against a dense Gaussian law
and the nonlinear paired simulation against the original physics.
"""
from common import np, save
from period_core import draws
from period_bounded import simulate
import ends_feedback as baseline
from etaudit_transport import FixedSign, pack, substitute
from etaudit_period import shift, carriers, fractions, bundle, AMP, mask
from etaudit_affine import dense, frozen, finite_control, real
from scipy.special import expit

SEED = 2957000000


def check_reduction():
    rows = []
    for m in (1, 2, 3):
        for shared in (True, False):
            rng = np.random.default_rng(SEED+m+10*int(shared))
            for i, K in enumerate((1, 2, 3, 4, 5, 7, 8, 11, 12, 28, 29, 30, 31, 32,
                                   33, 47, 48, 49, 96, 193, 384, 1025, 4056)):
                speed = rng.uniform(.5, 1.75)*np.array([1., m])
                heat = rng.uniform(.01, .18, size=2)
                sigma = rng.uniform(.018, .16, size=2)
                x = rng.uniform(.67, 1.36, size=2)*np.exp(2j*np.pi*rng.random(2))
                d = (rng.normal(size=2)+1j*rng.normal(size=2))*.01
                eps = rng.uniform(.01, .72)/K
                for first in (False, True):
                    current = frozen(m, x, heat, speed, sigma, eps, shared, first)
                    other = frozen(m, x, heat, speed, sigma, eps, shared)
                    exact = finite_control(other, real(d), K, current)
                    dual = 0.
                    if K <= 48:
                        f, L = dense([current]+[other]*(K-1), real(d))
                        target = L.T@np.linalg.solve(np.eye(len(f))+L@L.T, f)
                        dual = np.linalg.norm(target[:len(exact)]-exact)/(1.+np.linalg.norm(exact))
                    errs = []
                    for cyclic in (False, True):
                        h, c, norm = shift(x, d, K, m, eps, heat, speed, sigma, shared, carriers(m),
                               *fractions(m, 'exact'), first, True, True, cyclic)
                        tes = np.vstack([h, c[:1] if shared else c]).ravel()
                        val = np.linalg.norm(tes-exact)/(1.+np.linalg.norm(exact))
                        assert abs(norm-tes@tes)/(1.+norm) < 1.e-12
                        errs.append(val)
                    r = dict(seed=SEED+m+10*int(shared), K=K, m=m, shared=int(shared), first=int(first),
                           direct=errs[0], cyclic=errs[1], dense=dual, dense_checked=int(K<=48))
                    assert max(*errs, dual) < 2.e-9, r
                    rows.append(r)
    save('etaudit_period_solve', rows)
    print('solve', {k:max(r[k] for r in rows) for k in ('direct','cyclic','dense')}, flush=True)


def check_original():
    rows = []
    for m in (1, 2, 3):
        for j, (K, tau) in enumerate(((2, .18), (12, .0025), (12, .03), (12, 1./12.), (12, .72),
                              (48, 1./48.), (48, .72), (96, .72))):
            seed = SEED+1000*m+10*j
            n = 72
            d = draws(n, K, m, seed)
            b = bundle(d, m, tau, np.random.default_rng(seed+1), details=True)
            s = b['s']
            off = (2.*AMP*s)[:, None, None, None]
            alt = d[:7]+(d[7]+off*b['heat'], d[8]+off*b['clk'], d[9])
            x = bundle(alt, m, tau, FixedSign(-s), details=True)
            def distance(u, v):
                return max(np.max(abs(u[k]-v[k])) for k in ('w','p','a','Tp','Ta','heat','clk'))
            rev = distance(x, b)
            replay = 0.
            for t, k, ix in ((1., 'p', 'xp'), (-1., 'a', 'xn')):
                shift0 = (AMP*(s-t))[:, None, None, None]
                arg = substitute(d, b[ix])[:7]+(d[7]+shift0*b['heat'],d[8]+shift0*b['clk'],d[9])
                ref = simulate(arg, m, AMP*t, tau)[0]
                replay = max(replay, np.max(abs(b[k]-ref)))
            def cost(q):
                c = q[8].copy()
                c[mask(q), :, 1] = 0.
                return np.sum(q[7]**2+c**2, axis=(1, 2, 3))
            prior = .5*s*(cost(alt)-cost(d))+b['jp']-b['jn']
            ratio = np.max(abs(expit(prior)-b['w']))
            noise = d[9][..., 0]+1j*d[9][..., 1]
            err = 0.
            for k, h, t in (('p','Tp',1.), ('a','Ta',-1.)):
                alt_error = noise+t*(b['p']-b['a'])/d[6][:, None, :]
                post = prior+.5*t*np.sum(abs(alt_error)**2-abs(noise)**2, axis=(1, 2))
                err = max(err, np.max(abs(2.*expit(post)-1.-b[h])))
            fv = tuple(v.copy() for v in d)
            fv[7][:, K//2:] *= -1.
            fv[8][:, K//2:] *= -1.
            fv[9][:] *= -1.
            check = bundle(fv, m, tau, FixedSign(s), details=True)
            future = max(np.max(abs(b[k][:, :K//2+1]-check[k][:, :K//2+1])) for k in ('heat','clk'))
            src = baseline.bundle(d, m, tau, FixedSign(s), cap=1., details=True)
            reduced = bundle(d, m, tau, FixedSign(s), force=False, observation=False, details=True)
            reduction = distance(src, reduced)
            row = dict(seed=seed, n=n, m=m, K=K, tau=tau, reverse=rev, replay=replay,
                      prior=ratio, post=err, future=future, reduction=reduction,
                      trigger=b['info'][:, 5].mean()/K, min_weight=min(b['w'].min(), b['wneg'].min()))
            rows.append(row)
            print(m, K, tau, 'reverse', rev, 'reduction', reduction, flush=True)
            assert max(rev, replay, ratio, err, future, reduction)<1.e-7, row
    save('etaudit_period_check', rows)
    print('period', {k:max(r[k] for r in rows) for k in
                      ('reverse','replay','prior','post','future','reduction')}, flush=True)


if __name__ == '__main__':
    check_reduction()
    check_original()
