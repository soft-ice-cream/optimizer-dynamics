"""Two ALICE training labels for the exact *discrete averaged* scalar simulator.

The network receives only raw. Conditional probabilities are for the positive
class (either nonzero sign). Keep branch weights from sensor_score.target.
"""
from common import np, levels, save, record, time
import sensor_avg as sa
from scipy.special import expit, logsumexp

BRANCHES = {'triple': (1., -1., 0.), 'pair': (1., 0.), 'on': (1.,), 'off': (0.,)}
BOTH = BRANCHES['triple']


def _latent(n, s, eps, lam):
    # Keep all arithmetic, random sources, and batching identical to sensor_avg.draw.
    p = sa.params(n, s, False)
    k = (np.random.default_rng(s + 8).uniform(.28, .96, n)
         * np.random.default_rng(s + 9).choice([-1., 1.], n) * lam)
    w, rot = sa.low_independent(p, s + 1, eps / sa.P, sa.P * 12 - 1)
    obs = (np.random.default_rng(s + 2).standard_normal((n, 12, sa.P))
           * np.sqrt(sa.P) * p['sigma'][:, 0, None, None])
    return p, k, w, rot, obs


def _branch(p, k, w, rot, dt, sign):
    p['kappa'] = k * sign
    p['nonlinear'][:] = sign != 0.
    z = sa.low_path(p, w, rot, dt, 'avg')
    mu = np.sqrt(2.) * (z.reshape(len(k), 12, sa.P, 2) * sa.CARRIER).real.sum(-1)
    return z, mu


def _posterior(lp, lm):
    # One sign for the entire record. Mixing at individual times changes the model.
    return expit(np.logaddexp(lp, lm) - np.log(2.))


def _measurement(y, clean, s2):
    # Shared latent thermal innovations, but observation noise integrated out.
    e = y - clean[0.]
    def loglr(sign):
        shift = clean[sign] - clean[0.]
        return (shift * (e - .5 * shift)).sum((1, 2)) / s2
    return _posterior(loglr(1.), loglr(-1.))


def _path(z, p, k, rot, dt):
    # Shared latent state trajectory and clock. Thermal innovations integrated out.
    # Shift below is step_s(x) - step_0(x) from levels.skeleton_fn(..., 'avg').
    half = np.exp(.5 * dt * (-p['gamma'] + 1j * p['delta'][:, None] * np.array([0., 1.])))
    q = -.5 * np.expm1(-2. * dt * p['gamma']) * p['force']
    attenuation = np.exp(-2. * dt * p['clock']**2 * (~p['shared']))
    x = z[:, :-1]
    a, b = (x * half[:, None]).transpose(2, 0, 1)
    residual = z[:, 1:] * rot.transpose(1, 0, 2).conj() - x * (half * half)[:, None]

    def loglr(sign):
        c = (1j * dt * k * sign / np.sqrt(2.))[:, None]
        u = a + .5 * c * a.conj() * b
        v = b + .25 * c * a * a
        cm = c * attenuation[:, None]
        s1 = (cm * u.conj() * v) * half[:, 0, None]
        s2 = (.5 * cm * u * u) * half[:, 1, None]
        value = np.zeros(len(k))
        for j, shift in enumerate((s1, s2)):
            term = (shift.conj() * (residual[:, :, j] - .5 * shift)).real
            value += term.sum(1) / q[:, j]
        return value

    return _posterior(loglr(1.), loglr(-1.))


def _draw(n, s, eps, lam, law, measurement):
    p, k, w, rot, noise = _latent(n, s, eps, lam)
    signs = BRANCHES[law]
    dt = eps / sa.P
    clean = {}
    raw, states = [], []
    for sign in (BOTH if measurement else signs):
        z, mu = _branch(p, k, w, rot, dt, sign)
        clean[sign] = mu
        if sign in signs:
            raw.append(mu + noise)
            states.append(_path(z, p, k, rot, dt))
    if not measurement:
        return np.stack(raw, 1), np.stack(states, 1)
    variance = sa.P * p['sigma'][:, 0]**2
    observations = [_measurement(y, clean, variance) for y in raw]
    return np.stack(raw, 1), np.stack(observations, 1), np.stack(states, 1)


def _data(n, seed, eps, lam, law, measurement):
    groups = [_draw(min(n - j, 512), seed + 100 * (j // 512), eps, lam, law, measurement)
              for j in range(0, n, 512)]
    return tuple(np.concatenate(col, axis=0) for col in zip(*groups))


def _generate(seed, eps, lam, law, total, measurement):
    if law not in ('independent', 'pair', 'triple'):
        raise ValueError(f'Unsupported training law: {law}')
    if not np.isfinite(eps) or not np.isfinite(lam) or eps <= 0.:
        raise ValueError('eps must be positive and lam must be finite.')
    n = total // (3 if law == 'triple' else 2)
    if n < 1:
        raise ValueError('Need at least one complete group.')
    if law == 'independent':
        # The exact seed offsets are inherited from sensor_score.generate.
        if n > 30 * 512:
            raise ValueError('Independent branch seeds would overlap above 30720 records.')
        on = _data(n, seed, eps, lam, 'on', measurement)
        off = _data(n, seed + 3000, eps, lam, 'off', measurement)
        return tuple(np.concatenate([a, b], axis=1) for a, b in zip(on, off))
    return _data(n, seed, eps, lam, law, measurement)


def generate(seed, eps, lam, law='triple', total=6144):
    """Return (raw, posterior_measurement, posterior_path) with a grouped sample axis.

    raw.shape = (floor(total/L), L, 12, 16). Both labels have shape raw.shape[:2].
    This uses 3 trajectories per active source even when only 1 or 2 go into training.
    """
    return _generate(seed, eps, lam, law, total, True)


def generate_path(seed, eps, lam, law='triple', total=6144):
    """Return (raw, posterior_path) without extra counterfactual trajectory generation."""
    return _generate(seed, eps, lam, law, total, False)


def _check_reference():
    """Direct full Gaussian log densities. No shift simplification or vectorized steps."""
    n = 48
    errors = {}
    for idx, (eps, lam) in enumerate(((.06, 1.), (.015, 1.), (.06, 0.), (.06, 1.e-4))):
        dt = eps / sa.P
        p, k, w, rot, obs = _latent(n, 905000000 + 1000 * idx, eps, lam)
        clean = {s: _branch(p, k, w, rot, dt, s) for s in BOTH}
        s2 = (np.sqrt(sa.P) * p['sigma'][:, 0])**2
        q = levels.iso(p, dt)[0]**2
        det = np.exp(1j * dt * p['delta'][:, None] * np.array([0., 1.]))
        for sign, (z, mu) in clean.items():
            y = mu + obs
            lt, lm = [], []
            for c in BOTH:
                p['kappa'] = k * c
                p['nonlinear'][:] = c != 0.
                step = levels.skeleton_fn(p, dt, 'avg')
                pred = np.stack([step(x) for x in z[:, :-1].transpose(1, 0, 2)])
                inv = ((z[:, 1:].transpose(1, 0, 2) * rot.conj() - pred) / det)
                if sign == c:
                    errors['innovations'] = max(errors.get('innovations', 0.), abs(inv - w).max())
                lt.append(-.5 * (abs(inv)**2 / q).sum((0, 2)))
                lm.append(-.5 * ((y - clean[c][1])**2).sum((1, 2)) / s2)
            meas = _measurement(y, {c: a[1] for c, a in clean.items()}, s2)
            path = _path(z, p, k, rot, dt)
            for tag, logits, value in [('path', lt, path), ('measurement', lm, meas)]:
                weighted = np.stack(logits) + np.log([.25, .25, .5])[:, None]
                probs = np.exp(weighted - logsumexp(weighted, axis=0))
                key = tag + '_posterior'
                errors[key] = max(errors.get(key, 0.), abs(probs[:2].sum(0) - value).max())
                if not lam:
                    errors[tag + '_null'] = max(errors.get(tag + '_null', 0.), abs(value - .5).max())
                # Conditional equality of loss and gradient for an arbitrary single-record logit.
                f = y[:, 3, 5] - y[:, 7, 9]
                direct = (probs * np.logaddexp(0., -np.array([1., 1., -1.])[:, None] * f)).sum(0)
                soft = np.logaddexp(0., f) - value * f
                errors[tag + '_bce'] = max(errors.get(tag + '_bce', 0.), abs(direct - soft).max())
                g = (probs * (expit(f) - np.array([1., 1., 0.])[:, None])).sum(0)
                errors[tag + '_grad'] = max(errors.get(tag + '_grad', 0.), abs(g - (expit(f) - value)).max())
    assert max(errors.values()) < 2.e-10, errors
    return errors


def _gradients(raw, labels, weights, rng):
    # Directional finite differences through an ordinary hidden layer. Each term
    # retains its actual class weight and uses a probability in [0,1].
    x = raw.reshape(-1, 192)
    y = labels.reshape(-1)
    d = np.tile(weights, len(raw)) / len(raw)
    a = rng.normal(size=(192, 12)) / np.sqrt(192.)
    b = rng.normal(size=12) / np.sqrt(12.)
    h = np.tanh(x @ a)
    t = h @ b
    r = d * (expit(t) - y)
    da = x.T @ ((r[:, None] * b) * (1. - h**2))
    db = h.T @ r
    err = []
    for _ in range(5):
        u = rng.normal(size=a.shape) / np.sqrt(192.)
        v = rng.normal(size=b.shape)
        def obj(step):
            s = np.tanh(x @ (a + step * u)) @ (b + step * v)
            return np.dot(d, np.logaddexp(0., s) - y * s)
        ref = (obj(1.e-5) - obj(-1.e-5)) / 2.e-5
        err.append(abs(ref - (da * u).sum() - db @ v))
    return max(err)


def _diagnose(name, law, key, raw, y, weights, labels, rng, seed):
    # Compute standard errors over *sources*, not over dependent branches.
    d = np.array(weights)
    def mean(a):
        return float((a @ d).mean())
    def se(a):
        return float((a @ d).std(ddof=1) / np.sqrt(len(a)))
    def z(a):
        return mean(a) / max(1.e-18, se(a))
    mz = y - labels
    r = raw.reshape(len(raw), len(d), 192)
    trial = np.tanh(.75 * r[:, :, 31] + .25 * r[:, :, 116])
    return dict(case=name, law=law, key=key, seed=seed, sources=len(y), used=y.size,
                trajectories=(len(y) * (6 if law == 'independent' else 3) if key == 'measurement' else y.size),
                avg=mean(y), se=se(y), positive=float(y[:, :-1].mean()), null=float(y[:, -1].mean()),
                saturation=mean((y < .01) | (y > .99)), uncertain=mean((y >= .4) & (y <= .6)),
                brier=mean(mz**2), uncertainty=mean(y * (1 - y)),
                z_mean=z(mz), z_trial=z(mz * trial), z_calibration=z(mz * y),
                grad_abs_err=_gradients(raw[:128], y[:128], weights, rng))


def verify():
    import sensor_score as ss
    rows = []
    t = time.perf_counter()
    checks = _check_reference()
    rng = np.random.default_rng(905100000)
    checks.update(raw_abs=0., path_only_abs=0.)
    for i, (name, eps, lam) in enumerate((('half', .06, .5), ('full', .06, 1.), ('short', .015, 1.))):
        for j, law in enumerate(('triple', 'pair', 'independent')):
            seed = 906000000 + 100000 * i + 10000 * j
            raw, m, h = generate(seed, eps, lam, law=law)
            expected = ss.generate(seed, eps, lam, law)
            assert np.array_equal(raw, expected)
            assert m.shape == h.shape == raw.shape[:2]
            checks['raw_abs'] = max(checks['raw_abs'], abs(raw - expected).max())
            u, b = generate_path(seed, eps, lam, law=law)
            checks['path_only_abs'] = max(checks['path_only_abs'], abs(b - h).max())
            assert np.array_equal(u, raw) and np.array_equal(b, h)
            weights, d = ss.target(law)
            labels = (d + 1.) * .5
            for tag, y in (('measurement', m), ('path', h)):
                assert np.isfinite(y).all() and y.min() >= 0. and y.max() <= 1.
                row = _diagnose(name, law, tag, raw, y, weights, labels, rng, seed)
                rows.append(row)
                print(name, law, tag, 'saturation', round(row['saturation'], 5),
                      'mean', round(row['avg'], 6), flush=True)
    checks['grad_abs_err'] = max(r['grad_abs_err'] for r in rows)
    checks['max_z'] = max(abs(r[z]) for r in rows for z in ('z_mean', 'z_trial', 'z_calibration'))
    checks['time'] = time.perf_counter() - t
    assert checks['grad_abs_err'] < 2.e-8
    save('soft_oracle', rows)
    record('soft_oracle_check', checks)
    print(checks, flush=True)


def replicate_measurement():
    """Recheck the large calibration residual in full/pair/measurement on new draws."""
    parts, summaries = [], []
    labels = np.array([1., 0.])
    for j in range(24):
        seed = 907000000 + 1000 * j
        x, u, _ = generate(seed, .06, 1., 'pair', total=8192)
        trial = np.tanh(.75 * x[:, :, 1, 15] + .25 * x[:, :, 7, 4])
        v = u - labels
        cols = np.column_stack([q.mean(axis=1) for q in (v, v * trial, v * u)])
        parts.append(cols)
        summaries.append(dict(seed=seed, n=len(cols), mean=cols[:, 0].mean(),
                              trial=cols[:, 1].mean(), calibration=cols[:, 2].mean()))
        if (j + 1) % 6 == 0:
            print('Replication', j + 1, flush=True)
    x = np.concatenate(parts)
    se = x.std(axis=0, ddof=1) / np.sqrt(len(x))
    z = x.mean(axis=0) / se
    save('soft_oracle_replicates', summaries)
    record('soft_oracle_replication', dict(sources=len(x), labels=['mean', 'trial', 'calibration'],
                                          estimate=x.mean(axis=0), se=se, z=z))
    print('Replication z:', z, flush=True)


if __name__ == '__main__':
    verify()
    replicate_measurement()
