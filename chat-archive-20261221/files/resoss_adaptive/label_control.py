"""Single-record smooth resonant summaries and pilot-weighted ALICE gradients."""
from common import np, time, ci, ROOT, save, record
from scipy.special import expit
import action_score as sc
import sensor_avg as sa
import soft_oracle as so
from orientation import soft, TRAP, SLOPE
from modal_likelihood import times

CASES = [('half', .06, .5, 128), ('full', .06, 1., 16), ('short', .015, 1., 128)]
LAWS = ['independent', 'triple']
METHODS = ['hard', 'measurement', 'path', 'mix', 'hp', 'hard_equal', 'measurement_equal', 'path_equal']
REPS, STEPS, ROWS = 10, 128, 384
RHO = .001
HIDDEN = 16
PILOT = 1536
BUDGET = 6144
UNITS = np.eye(3)
WEIGHTS = {'triple': np.array([.25, .25, .5]), 'independent': np.array([.5, .5])}


def features(z, eps):
    """No fitted preprocessing. All transforms are smooth and use one record only."""
    r = np.sqrt(z.real**2 + z.imag**2 + .085**2)
    u = z / r
    psi = u[:, :, 1] * u[:, :, 0].conj()**2
    mid = .5 * (psi[:, :-1] + psi[:, 1:])
    dpsi = (psi[:, 1:] * psi[:, :-1].conj()).imag
    q = .1375 * .465 * eps
    dr = np.diff(r, axis=1)
    rmid = .5 * (r[:, 1:] + r[:, :-1])
    obs = .5 * (dr * dr).mean(1) + .0003
    A = rmid.mean(1)**2
    k = eps * .62 / np.sqrt(2.)
    a, b = rmid.transpose(2, 0, 1)
    radial = np.stack([-a * b, .5 * a * a], axis=2) * (k * mid.imag)[:, :, None]
    angular = k * (.5 * a * a / b - 2. * b) * mid.real
    eig, U = times(eps)
    t = ((dr + .1375 * eps * rmid).transpose(0, 2, 1) @ U)
    f = radial.transpose(0, 2, 1) @ U
    p = 1. / (q + obs[:, :, None] * eig)
    w = (t * f * p).sum(2)
    H = (f * f * p).sum(2)
    xi = np.array([4., 1.]) / A
    vn = (xi * obs).sum(1)
    base = q * xi.sum(1)
    variance = base[:, None] + vn[:, None] * eig
    ones = U.sum(0)
    v = (1.3 * eps)**2 / 3.
    y, g = dpsi @ U, angular @ U
    def ang(speed):
        inv = 1. / (variance + speed)
        a0 = g * inv
        factor = v * (a0 @ ones) / (1. + v * (inv @ (ones * ones)))
        G = a0 - factor[:, None] * inv * ones
        return (G * y).sum(1), (G * g).sum(1)
    wc, hc = ang(0.)
    wi, hi = ang(8. * eps * 1.125**2)
    wr, hr = w.sum(1), H.sum(1)
    W = np.column_stack([w, wr, wc, wr + wc, wr + wi])
    V = np.column_stack([H, hr, hc, hr + hc, hr + hi])
    norm = (W * W - V) / (1. + V)
    rough = (dpsi * dpsi).mean(1)
    common = np.log((rough + .001) / (base + 2. * vn + .001))
    slopes = np.einsum('ntj,t->nj', r, SLOPE)
    center = psi @ TRAP
    J = center.real**2 + center.imag**2
    x = np.column_stack([2. * np.tanh(.5 * norm), np.log1p(V) - 1.,
                         np.tanh(common), 2. * J - 1., np.tanh(A - 1.),
                         np.tanh(500. * slopes**2), np.tanh(500. * slopes[:, 0] * slopes[:, 1]),
                         np.log(obs / .015)])
    assert x.shape[1] == 21 and np.isfinite(x).all()
    return x


def sample(seed, eps, lam, law, total, all_labels=True):
    """One independent row is a source triple or an independent positive/negative pair."""
    if all_labels:
        raw, pm, pz = so.generate(seed, eps, lam, law, total=total)
    else:
        raw, pz = so.generate_path(seed, eps, lam, law, total=total)
        pm = np.full_like(pz, np.nan)
    ph = np.ones_like(pz)
    ph[:, -1] = 0.
    labels = np.stack([ph, pm, pz], -1)
    x = features((raw @ sa.BASIS).reshape(-1, 12, 2), eps)
    return x.reshape(*raw.shape[:2], -1), labels, WEIGHTS[law]


def init(seed, p):
    return sc.init(p, HIDDEN, 1, np.random.default_rng(seed))


def _forward(x, w):
    """Forward and Jacobian factors for a two-hidden-layer network."""
    out, a, b = sc.forward(x, w)
    last = w[4].T * (1. - b**2)
    first = (last @ w[2].T) * (1. - a**2)
    return out[:, 0], a, b, first, last


def grads(x, labels, d, w, c):
    """Gradient of weighted BCE(c*f_theta,y)/c^2 for a deterministic minibatch."""
    X = x.reshape(-1, x.shape[-1])
    v, a, b, first, last = _forward(X, w)
    err = ((expit(c * v.reshape(labels.shape)) - labels) * d / (c * len(x))).reshape(-1, 1)
    r, q = err * first, err * last
    return [X.T @ r, r.sum(0), a.T @ q, q.sum(0), b.T @ err, err.sum(0)]


def all_grads(batch, w, c):
    """One full gradient per source and per label. Axis order (source, label, parameter)."""
    x, labels, d = batch
    X = x.reshape(-1, x.shape[-1])
    v, a, b, first, last = _forward(X, w)
    slopes = ((expit(c * v.reshape(*x.shape[:2], 1)) - labels) * d[None, :, None] / c)
    jac = np.column_stack([(X[:, :, None] * first[:, None, :]).reshape(len(X), -1), first,
                           (a[:, :, None] * last[:, None, :]).reshape(len(X), -1), last,
                           b, np.ones(len(X))])
    return np.einsum('nlk,nlp->nkp', slopes, jac.reshape(*x.shape[:2], -1))


def covariance(batch, w, c):
    x, y, d = batch
    s = np.zeros((3, 3))
    mu = 0.
    for j in range(0, len(x), 256):
        g = all_grads((x[j:j+256], y[j:j+256], d), w, c)
        s += np.einsum('nkp,njp->kj', g, g)
        mu = mu + g.sum(0)
    C = (s - mu @ mu.T / len(x)) / (len(x) - 1)
    return .5 * (C + C.T)


def minimum(C):
    """Pilot covariance with a fixed trace-scaled ridge. Enumerate simplex faces."""
    p = len(C)
    M = C + (RHO * np.trace(C) / p + 1.e-14) * np.eye(p)
    best, arg = np.inf, None
    for mask in range(1, 1 << p):
        subset = [j for j in range(p) if (mask >> j) & 1]
        v = np.linalg.solve(M[np.ix_(subset, subset)], np.ones(len(subset)))
        if v.min() < 0.:
            continue
        a = np.zeros(p)
        a[subset] = v / v.sum()
        value = a @ M @ a
        if value < best:
            arg, best = a, value
    grad = M @ arg
    assert grad.min() >= best - 1.e-9 * (1. + np.linalg.norm(M))
    return arg


def pair_coeff(C):
    a = minimum(C[np.ix_([0, 2], [0, 2])])
    return np.array([a[0], 0., a[1]])


def train(batch, alpha, n, init_model, seed, c):
    x, Y, d = batch
    active, = np.where(alpha > 0.)
    lab = Y[:n, :, active] @ alpha[active]
    assert (lab >= -1.e-14).all() and (lab <= 1. + 1.e-14).all()
    g = np.random.default_rng(seed)
    w = [v.copy() for v in init_model]
    u = [np.zeros_like(v) for v in w]
    m = [v.copy() for v in u]
    for t in range(STEPS):
        ix = g.integers(0, n, size=ROWS // len(d))
        grad = grads(x[ix], lab[ix], d, w, c)
        step = .003 * (.03 + .485 * (1. + np.cos(np.pi * t / STEPS)))
        for j, a in enumerate(grad):
            u[j] = .9 * u[j] + .1 * a
            m[j] = .999 * m[j] + .001 * a * a
            w[j] *= 1. - .01 * step
            w[j] -= step * u[j] / (1. - .9**(t+1)) / (np.sqrt(m[j] / (1. - .999**(t+1))) + 1.e-8)
    return w


def check():
    """Numerical training checks only, no test or tuning data."""
    errors = {}
    rng = np.random.default_rng(930050000)
    start = time.perf_counter()
    for j, law in enumerate(LAWS):
        x, y, d = batch = sample(930100000 + j*10000, .06, .5, law, 384)
        c = .25
        w = init(930099000, x.shape[-1])
        values = all_grads(batch, w, c)
        C = covariance(batch, w, c)
        exact = np.einsum('nkp,njp->kj', values - values.mean(0), values - values.mean(0)) / (len(x) - 1)
        errors[law + '_cov'] = abs(exact - C).max()
        weights = [*UNITS, minimum(C), pair_coeff(C)]
        for a in weights:
            label = y @ a
            direct = grads(x, label, d, w, c)
            vec = np.concatenate([u.ravel() for u in direct])
            err = abs(vec - a @ values.mean(0)).max()
            errors[law + '_avg'] = max(errors.get(law + '_avg', 0.), err)
            for _ in range(3):
                v = [rng.normal(size=u.shape) / np.sqrt(u.size) for u in direct]
                def objective(h):
                    z = sc.forward(x.reshape(-1, x.shape[-1]), [b + h * u for b, u in zip(w, v)])[0]
                    f = z.reshape(label.shape) * c
                    return ((np.logaddexp(0., f) - label * f) @ d).mean() / c**2
                ref = (objective(1.e-5) - objective(-1.e-5)) / 2.e-5
                diff = abs(ref - sum((z * u).sum() for z, u in zip(direct, v)))
                errors[law + '_derivative'] = max(errors.get(law + '_derivative', 0.), diff)
        fit = train(batch, weights[-1], len(x), w, 930100000 + 10000*j + 6000, c)
        assert all(np.isfinite(t).all() for t in fit)
        z = rng.standard_normal((64, 12, 2)) + 1j * rng.standard_normal((64, 12, 2))
        e = abs(features(z, .06) - np.concatenate([features(p, .06) for p in np.split(z, 8)])).max()
        errors[law + '_separate'] = e
    assert max(errors.values()) < 1.e-7
    errors['params'] = sum(a.size for a in w)
    errors['seconds'] = time.perf_counter() - start
    print(errors)
    record('label_check', errors)


if __name__ == '__main__':
    check()
