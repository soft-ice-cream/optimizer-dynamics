"""Retrospective low-cost physical gates. No optimization on formal data.

Development grid and held-out comparison are separate. All results are
independent of the gate optimizer and use only saved arrays. The gate
itself sees features, not observations or realized phase labels.
"""
from common import ROOT, np, save
from scipy.special import logsumexp, stdtr, bdtr
from scipy.stats import t
import sys

GROUPS = 'IJKLMNO'
NS = (512, 2048, 8192)
FORMULAS = ('balanced', 'pilot', 'micro')
REF = np.array([.08, .04, .4, .35, .04, .01, .06, .02])
TRIALS = tuple(f'{n}_{s}' for n in NS for s in
               ('local_slow', 'local_plain', 'local_anti', 'local_full', 'local_linear',
                'local_plain_physical', 'local_full_physical', 'local_plain_raw', 'global'))
BASE = ('prior', 'bias', 'poly', 'first', 'student')
GUARD = .0001


def protect(logp, y):
    r2 = np.square(y).sum(axis=1)
    ref = np.log(6. / (16. * np.pi**2)) - 4. * np.log1p(r2 / 4.)
    return np.logaddexp(logp + np.log1p(-GUARD), ref[:, None] + np.log(GUARD))


def gate(x, eta=.5, rho=1.):
    h = np.expm1(x[:, 28])
    assert h.min() >= 0. and np.isfinite(h).all()
    a = 3. * eta * h / (.88 * (1. + h / 2.))
    c = 4. * a * h
    w = h**2 / (rho**2 + h**2)
    poly = (1. - w) / (1. + a + c)
    z = np.zeros_like(h)
    p = np.column_stack((w / 8., z, c * poly, poly, a * poly, z, 5. * w / 8., w / 4.))
    assert np.min(p) >= 0. and np.max(abs(p.sum(1) - 1.)) < 1.e-13
    return p


def mixture(scores, p):
    # logsumexp with positive weights is robust to exact zeros.
    idx = [0, 2, 3, 4, 6, 7]
    out = logsumexp(scores[:, idx], b=p[:, idx], axis=1)
    assert np.isfinite(out).all()
    return out


def develop():
    held = []
    for k in GROUPS:
        for j in (0, 1):
            with np.load(ROOT / 'gate_dev_cache' / f'{k}_{j}.npz', allow_pickle=False) as f:
                assert int(f['s']) == 3973000000 + 400000 * GROUPS.index(k) + 50000 * j
                held.append((k, j, f['b__X'], f['b__local'], f['b__Y']))
    out = []
    for eta in (.25, .5, 1.):
        for rho in (.5, 1., 2.):
            vals = []
            for k, j, X, L, Y in held:
                p = gate(X, eta, rho)
                m = np.column_stack([mixture(L, p), logsumexp(L, b=REF, axis=1), L[:, 0]])
                vals.append(protect(m, Y).mean(axis=0))
            score, prior, first = np.mean(vals, axis=0)
            out.append(dict(eta=eta, rho=rho, dev_files=len(held), score=score,
                            prior=score-prior, first=score-first))
    selected = max(out, key=lambda r: r['score'])
    assert selected['eta'] == .5 and selected['rho'] == 1.
    save('gateaudit_development', out)
    print('Fixed before testing', selected)


def one(k, j):
    seed = 3980000000 + 1000000 * GROUPS.index(k) + 40000 * j
    with np.load(ROOT / 'gateform_data' / f'test_{k}_{j:02d}.npz', allow_pickle=False) as f:
        assert int(f['seed']) == seed
        X, P = f['b__X'], f['b__Xphysical']
        plain, fine, y = f['b__local'], f['b__fine_local'], f['Y']
        assert X.shape == P.shape == (1536, 33)
        assert np.array_equal(X[:, :23], P[:, :23])
        assert plain.shape == fine.shape == (1536, 8)
        assert y.shape == (1536, 4)
    weights = (gate(X, 1.), gate(X), gate(P))
    def scores(L):
        q = [mixture(L, p) for p in weights]
        return np.column_stack([*q, logsumexp(L, b=REF, axis=1), L[:, 7], L[:, 3], L[:, 0], L[:, 6]])
    r = scores(plain)
    protected, refined = protect(r, y), protect(scores(fine), y)
    if k == 'O':
        assert np.array_equal(protected, refined)
    with np.load(ROOT / 'gateform_scores' / f'score_{k}_{j:02d}.npz', allow_pickle=False) as f:
        assert int(f['seed']) == seed
        keys = list(f['keys'])
        base = [keys.index(name) for name in BASE]
        ids = [keys.index(name) for name in TRIALS]
        ll, hi, raw = f['ll'], f['fine'], f['raw']
        err = max(abs(x[:, base] - z[:, len(FORMULAS):]).max()
                  for x, z in [(ll, protected), (hi, refined), (raw, r)])
        assert np.isfinite(err) and err < 1.e-9
        peak = f['peak'] > 4.
    names = FORMULAS + BASE + TRIALS
    def combine(a, b):
        return np.column_stack([a, b[:, ids]])
    main, dense, direct = combine(protected, ll), combine(refined, hi), combine(r, raw)
    assert np.isfinite(np.stack([main, dense, direct])).all()
    gain = main - main[:, names.index('first'):names.index('first')+1]
    return [dict(group=k, repeat=j, seed=seed, method=name, ll=main[:, i].mean(),
                 fine=dense[:, i].mean(), raw=direct[:, i].mean(), gain=gain[:, i].mean(),
                 sat=gain[peak, i].sum()/len(y), other=gain[~peak, i].sum()/len(y),
                 saturation=peak.mean(), maxdiff=err) for i, name in enumerate(names)]


def contrast(x):
    mu, stderr = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    width = t.ppf(.975, len(x) - 1) * stderr
    w, l = int((x > 0.).sum()), int((x < 0.).sum())
    return dict(delta=mu, se=stderr, lo=mu-width, hi=mu+width, wins=w, losses=l,
                p=2.*stdtr(len(x)-1, -abs(mu)/stderr) if stderr else float(mu == 0.),
                sign=min(1., 2.*bdtr(min(w, l), w+l, .5)) if w+l else 1.)


def adjust(rows):
    for tag in ('p', 'sign'):
        order = np.argsort([r[tag] for r in rows])
        bound = 0.
        for i, j in enumerate(order):
            bound = min(1., max(bound, (len(rows) - i) * rows[j][tag]))
            rows[j][tag+'_holm'] = bound
    for r in rows:
        both = max(r['p_holm'], r['sign_holm']) < .05
        concord = np.sign(r['delta']) == np.sign(r['wins'] - r['losses'])
        r['result'] = int(np.sign(r['delta'])) if both and concord else 0


def evaluate():
    data = []
    for k in GROUPS:
        for j in range(20):
            data.extend(one(k, j))
    names = FORMULAS + BASE + TRIALS
    fields = ('ll', 'fine', 'raw', 'gain', 'sat', 'other')
    assert len(data) == 140 * len(names)
    idx = {(u['group'], u['repeat'], u['method']): u for u in data}
    assert len(idx) == len(data)
    allscores = np.asarray([[[[idx[k, j, name][tag] for tag in fields] for j in range(20)]
                              for name in names] for k in GROUPS])
    means, pooled, groups, other = [], [], [], []
    for k, scores in zip([*GROUPS, 'all'], [*allscores, allscores.mean(axis=0)]):
        for i, name in enumerate(names):
            mean = scores[i].mean(axis=0)
            means.append(dict(group=k, method=name, **dict(zip(fields, mean))))
        for i, method in enumerate(FORMULAS):
            for name in TRIALS + BASE:
                delta = scores[i] - scores[names.index(name)]
                u = dict(group=k, method=method, baseline=name, **contrast(delta[:, 0]),
                         fine=delta[:, 1].mean(), raw=delta[:, 2].mean(),
                         sat=delta[:, 4].mean(), other=delta[:, 5].mean())
                assert abs(u['delta']-u['sat']-u['other']) < 1.e-12
                if name.endswith('_local_slow'):
                    (pooled if k == 'all' else groups).append(u)
                else:
                    other.append(u)
    assert len(pooled) == 9 and len(groups) == 63
    adjust(pooled)
    adjust(groups)
    save('gateaudit_runs', data)
    save('gateaudit_means', means)
    save('gateaudit_primary', pooled)
    save('gateaudit_groups', groups)
    save('gateaudit_other', other)
    for r in pooled:
        print(r['method'], r['baseline'], *[format(r[s], '.6g') for s in
              ('delta', 'lo', 'hi', 'fine', 'raw', 'p_holm', 'sign_holm', 'result')])


if __name__ == '__main__':
    if sys.argv[1] == 'dev':
        develop()
    elif sys.argv[1] == 'test':
        evaluate()
    else:
        raise ValueError('Use dev or test.')
