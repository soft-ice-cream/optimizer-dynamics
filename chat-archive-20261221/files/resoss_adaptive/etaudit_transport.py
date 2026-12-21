"""Independent checks for finite two-endpoint charts, using only held-out seeds.

Run from resoss_adaptive with python -B -u etaudit_transport.py.
All output is placed under results/etaudit_*.csv.
"""
from common import np, save
from period_core import draws, S
from period_bounded import simulate
from ends_transport import AMP, LO, HI, prep, initial
from ends_feedback import bundle, pair
from scipy.special import expit

SEED = 2951000000
ROOT = np.sqrt(2.0)


class FixedSign:
    def __init__(self, sign):
        self.sign = np.asarray(sign)

    def random(self, n):
        return np.broadcast_to(np.where(self.sign > 0., 0., 1.), (n,))


def substitute(d, z):
    return (ROOT*z.real, -ROOT*z.imag) + d[2:]


def coef(d, m, tau, width, z):
    a = prep(substitute(d, z), m, tau, width=width)
    return a['angular'], a['f'], a['inverse']


def logit_rad(r, inverse):
    # L(r) = log(exp(h(r-lo))-1) - log(1-exp(-h(hi-r))).
    # Kept separate from the forward map's log1p formulas.
    v = (r-LO)*inverse
    u = (r-HI)*inverse
    with np.errstate(divide='ignore'):
        return v+np.log(-np.expm1(-np.maximum(v, 0.))) - np.log(-np.expm1(np.minimum(u, 0.)))


def inv_rad(y, power, coeff, inv):
    cap = 8./(inv*HI**power)
    if power:
        cap = np.minimum(cap, .7/(power*HI**(power-1)))
    coeff = np.clip(coeff, -cap, cap)
    slope = inv*np.tanh(.5*(HI-LO)*inv)
    target = logit_rad(y, inv)
    lower = np.full_like(y, LO)
    upper = np.full_like(y, HI)
    for _ in range(52):
        x = .5*(lower+upper)
        side = logit_rad(x, inv)+slope*coeff*x**power < target
        lower = np.where(side, x, lower)
        upper = np.where(side, upper, x)
    x = .5*(lower+upper)

    assert np.min(y) > LO and np.max(y) < HI
    # Evaluate L'(x)/L'(y) in logit coordinates. Forming y-LO twice
    # has poor conditioning near a boundary and loses 9 digits in a stress set.
    v = logit_rad(x, inv)
    length = (HI-LO)*inv
    k = slope*coeff*x**power
    denom = lambda q: np.logaddexp(0., q)+np.logaddexp(0., q-length)
    ratio = np.exp(k+denom(v)-denom(v+k))
    taper = np.exp(v-denom(v))*(-np.expm1(-length))**2/(1.+np.exp(-length))
    jac = y*ratio*(1.+taper*coeff*power*x**(power-1))/x
    return x, jac


def inverse(d, m, tau, t, width, y):
    # Undo the triangular radial maps in the opposite order.
    r = abs(y)
    phi = np.angle(y)
    ang = phi[:, 1]-m*phi[:, 0]
    z = np.full_like(y, .5*(LO+HI))
    _, f, inv = coef(d, m, tau, width, z)
    c = t*np.sin(ang)*2**(-.5*(m+1))
    x2, j2 = inv_rad(r[:, 1], 0, -c*r[:, 0]**m*f[:, 1], inv[:, 1])
    x1, j1 = inv_rad(r[:, 0], m-1, c*m*x2*f[:, 0], inv[:, 0])
    rad = np.stack([x1, x2], axis=1)
    g = coef(d, m, tau, width, rad.astype(complex))[0]
    q = g[:, 1]-m*g[:, 0]
    b = t/np.maximum(1., abs(t*q)/.7)
    lo, hi = ang-.8, ang+.8
    for _ in range(52):
        v = .5*(lo+hi)
        s = v-b*q*np.cos(v) < ang
        lo, hi = np.where(s, v, lo), np.where(s, hi, v)
    psi = .5*(lo+hi)
    init = rad*np.exp(1j*(phi+(b*np.cos(psi))[:, None]*g))
    return init, np.log(j1*j2*(1.+b*q*np.sin(psi)))


def check_maps():
    rows = []
    # Include examples with active caps and sharp radial tapers.
    for m in (1, 2, 3):
        for j, (K, tau, amp, width) in enumerate((
            (2, .0001, .8, .3), (12, .03, .8, 1.), (48, .72, .8, .5),
            (12, 2., 2., 1.), (12, 20., 5., 4.))):
            n = 640
            seed = SEED+10000*m+j
            d = draws(n, K, m, seed)
            a0 = prep(d, m, tau, width=width)
            x = a0['x']
            eps0 = 1.e-6
            zp, lp = initial(a0, eps0)
            zn, ln = initial(a0, -eps0)
            dinit = np.max(abs(.5*(zp-zn)/eps0+a0['v'])/(1.+abs(a0['v'])))
            djac = np.max(abs(.5*(lp-ln)/eps0+a0['div'])/(1.+abs(a0['div'])))
            assert max(dinit, djac) < 2.e-6, (m, K, tau, width, dinit, djac)
            for s in (-1, 1):
                t = s*amp
                y, l = initial(a0, t)
                v, h = inverse(d, m, tau, t, width, y)
                u, _ = inverse(d, m, tau, t, width, x)
                z = initial(prep(substitute(d, u), m, tau, width=width), t)[0]
                # Derivative in a random orientation by a fourth-order stencil.
                g = np.random.default_rng(seed+123)
                R = np.linalg.qr(g.normal(size=(4, 4)))[0]
                R[:, 0] *= np.linalg.det(R)
                eps = min(2.e-6, .1*np.min(np.minimum(abs(x)-LO, HI-abs(x))))
                def mapped(sx):
                    return initial(prep(substitute(d, sx), m, tau, width=width), t)[0]
                grad = []
                for k in range(4):
                    r = eps*(R[:2, k]+1j*R[2:, k])
                    p = (8*(mapped(x+r)-mapped(x-r))-(mapped(x+2*r)-mapped(x-2*r)))/(12*eps)
                    grad.append(np.column_stack([p.real, p.imag]))
                orient, lj = np.linalg.slogdet(np.stack(grad, axis=-1))
                assert np.min(orient) > 0
                row = dict(seed=seed, n=n, K=K, m=m, tau=tau, amp=amp, width=width, s=s,
                           left=np.max(abs(x-v)), right=np.max(abs(x-z)), dinit=dinit, djac=djac,
                           jac_log_inverse=np.max(abs(l-h)), fd_log_jac=np.max(abs(lj-l)),
                           min_J=np.exp(l.min()), max_J=np.exp(l.max()), mean_J=np.exp(l).mean())
                rows.append(row)
                assert max(row['left'], row['right']) < 1.e-9, row
                assert row['jac_log_inverse'] < 1.e-5 and row['fd_log_jac'] < 1.e-3, row
    save('etaudit_charts', rows)
    print('charts', {k:max(r[k] for r in rows) for k in
                     ('left', 'right', 'jac_log_inverse', 'fd_log_jac')}, flush=True)


def pack(h, c, shared):
    return np.concatenate([h, c[:, :, :1] if shared else c], axis=2).reshape(len(h), -1)


def replace(d, z, shared):
    a = z.reshape(len(z), d[7].shape[1], 3 if shared else 4, S)
    c = a[:, :, 2:]
    if shared:
        c = np.repeat(c, 2, axis=2)
    return tuple(np.repeat(v, len(z), axis=0) for v in d[:7])+(a[:, :, :2].copy(),
            c.copy(), np.repeat(d[9], len(z), axis=0))


def check_jacobian():
    rows = []
    for m in (1, 2, 3):
        for shared in (0, 1):
            K = 3
            for j, (tau, cap, s, kind) in enumerate((
                (.01, 1., 1, 'average'), (.72, 1., -1, 'exact'), (.72, .01, 1, 'exact'))):
                seed = SEED+50000+m*1000+shared*100+j
                d = draws(1, K, m, seed, clock='shared' if shared else 'independent')
                x = pack(d[7], d[8], shared)
                size = x.shape[1]
                step = 1.e-5
                z = x+step*np.r_[np.eye(size), -np.eye(size)]
                f = lambda q, t: bundle(replace(d, q, shared), m, tau, FixedSign(t),
                                       details=True, cap=cap, kind=kind)
                b = f(z, s)
                u = pack(b['heat'], b['clk'], shared)
                # Jacobian of the map z -> Omega = z+s A u. Include all independent columns.
                diff = (u[:size]-u[size:]).T/(2.*step)
                J = np.eye(size)+s*AMP*diff
                idx = np.arange(size)//(size//K)
                future = abs(diff[idx[:, None] <= idx[None, :]]).max()
                resp = np.linalg.norm(diff)
                det = np.linalg.det(J)
                v = f(x, s)
                w = pack(v['heat'], v['clk'], shared)
                y = x+2.*s*AMP*w
                reverse = f(y, -s)
                rev = np.max(abs(y-2.*s*AMP*pack(reverse['heat'], reverse['clk'], shared)-x))
                err = max(np.max(abs(v[k]-reverse[k])) for k in ('w', 'p', 'a', 'Tp', 'Ta'))
                row = dict(seed=seed, m=m, shared=shared, K=K, tau=tau, cap=cap, s=s, kind=kind,
                           size=size, future=future, jac_norm=resp, determinant=det,
                           reverse=rev, posterior=err, cap_hits=v['info'][0, 5])
                rows.append(row)
                assert max(future, abs(det-1.), rev, err) < 1.e-9 and resp > 0, row
    save('etaudit_triangular', rows)
    print('triangular', {k:max(r[k] for r in rows) for k in ('future', 'reverse', 'posterior')}, flush=True)


def check_ratio():
    rows = []
    for m in (1, 2, 3):
        for K, tau in ((2, .15), (12, .01), (48, .02), (12, .72), (48, .72)):
            for shared in (0, 1):
                n = 512
                seed = SEED+100000+50000*m+K*1000+int(100*tau)+100*shared
                d = draws(n, K, m, seed, clock='shared' if shared else 'independent')
                g = np.random.default_rng(seed+200000)
                b = bundle(d, m, tau, np.random.default_rng(seed+200000), details=True, cap=1.)
                x = (d[0]-1j*d[1])/ROOT
                z = pack(d[7], d[8], shared)
                u = pack(b['heat'], b['clk'], shared)
                loc = z + (AMP*b['s'])[:, None]*u
                F = []
                prior = []
                err = inv_err = 0.
                for s, k, v in ((1, 'p', 'xp'), (-1, 'a', 'xn')):
                    init, lj = inverse(d, m, tau, AMP*s, 1., b[v])
                    inv_err = max(inv_err, np.max(abs(init-x)))
                    prior.append(lj-.5*np.sum((loc-s*AMP*u)**2, axis=1))
                    raw = (loc-s*AMP*u).reshape(n, K, 3 if shared else 4, S)
                    clk = np.repeat(raw[:, :, 2:], 2, axis=2) if shared else raw[:, :, 2:]
                    arg = substitute(d, b[v])[:7]+(raw[:, :, :2], clk, np.zeros_like(d[9]))
                    v0 = simulate(arg, m, s*AMP, tau)[0]
                    F.append(v0)
                    ref = v0+d[6][:, None, :]*(d[9][..., 0]+1j*d[9][..., 1])
                    err = max(err, np.max(abs(ref-b[k])))
                pred = expit(prior[0]-prior[1])
                post = 0.
                for key, label in (('p', 'Tp'), ('a', 'Ta')):
                    scores = [p-.5*np.sum(abs((b[key]-f)/d[6][:, None, :])**2, axis=(1, 2))
                              for f, p in zip(F, prior)]
                    ref = 2.*expit(scores[0]-scores[1])-1.
                    post = max(post, np.max(abs(ref-b[label])))
                s0 = np.where(g.random(n)<expit(b['jp']-b['jn']), 1., -1.)
                y, M, T = pair(b)
                rawM = .5*(np.exp(b['jp'])+np.exp(b['jn']))
                row = dict(seed=seed, n=n, m=m, K=K, tau=tau, shared=shared,
                           sign_errors=np.sum(s0!=b['s']), inverse=inv_err, pair_replay=err,
                           ratio=np.max(abs(pred-b['w'])), soft=post, zero_weight=np.sum(M==0),
                           zero_via_subtract=np.sum(1.-b['w']==0),
                           weight_sum=np.max(abs(.5*(M[:n]+M[n:])-rawM)),
                           bound=np.max(abs(T)), mean_weight=M.mean(), mean_se=rawM.std()/np.sqrt(n),
                           ess_ratio=rawM.mean()**2/(rawM@rawM/n), min_M=rawM.min(),
                           max_M=rawM.max(), cap_fraction=b['info'][:, 5].mean()/K)
                rows.append(row)
                assert max(row[k] for k in ('inverse','pair_replay','ratio','soft','weight_sum',
                                              'sign_errors')) < 1.e-8, row
    save('etaudit_ratio', rows)
    print('ratios', {k:max(r[k] for r in rows) for k in ('inverse', 'pair_replay', 'ratio', 'soft',
          'weight_sum', 'zero_weight', 'cap_fraction')}, flush=True)


if __name__ == '__main__':
    check_maps()
    check_jacobian()
    check_ratio()
