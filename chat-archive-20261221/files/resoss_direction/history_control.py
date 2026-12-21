"""Ridge controls using only the 96 observed steps of each channel.

Run python history_control.py to fit from learn0/1 and select on dev0/1.
predict(a, pre, pos) loads the saved coefficients and returns two [B,96]
forecasts in the order pooled, bypos. It needs no work directory.
"""
from functools import lru_cache
from hashlib import sha256
from data import H, N, POS, WORK, OUT, WEIGHTS, base_input, json, np, write


GRID = (1, 10, 100, 500, 2000, 5000)
ARCHIVE = OUT / 'history_weights.npz'
ORIGINAL = WEIGHTS / 'history.npy'


def design(a, pre, pos):
    a = np.asarray(a)
    pre = np.asarray(pre, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < N or pre.shape != (len(a), N):
        raise ValueError('Expected a [B,>=96] and pre [B,96]')
    p = np.broadcast_to(np.asarray(pos, dtype=np.float64), (len(a),))
    # Allow the nominal positions to be supplied in either float32 or float64.
    j = np.argmin(np.abs(p[:, None] - POS), axis=1)
    if not np.allclose(p, POS[j], atol=1.e-8, rtol=0.):
        raise ValueError('Expected one of the six trained nominal positions')
    x = base_input(a[:, :N].astype(np.float64, copy=False), pre, POS[j])
    if not np.isfinite(x).all():
        raise ValueError('The two visible histories must be finite')
    return x, j


def apply(x, j, w):
    if w.ndim == 2:
        return x @ w
    out = np.empty((len(x), H), np.float64)
    for k in range(len(POS)):
        mask = (j == k)
        out[mask] = x[mask] @ w[k]
    return out


@lru_cache(None)
def coefficients():
    with np.load(ARCHIVE) as f:
        np.testing.assert_array_equal(f['pos'], POS)
        return f['pooled'], f['bypos']


def predict(a, pre, pos):
    x, j = design(a, pre, pos)
    pooled, bypos = coefficients()
    return apply(x, j, pooled), apply(x, j, bypos)


def load_part(stage, i):
    if stage not in ('learn', 'dev') or i not in (0, 1):
        raise ValueError('Only the training and development splits are used')
    with np.load(WORK / f'{stage}{i}.npz') as d:
        x, j = design(d['a'], d['pre'], d['pos'])
        return x, j, d['y']


def accumulate():
    dim = N * 2 + 1
    g = np.zeros((len(POS), dim, dim))
    h = np.zeros((len(POS), dim, H))
    counts = []
    for i in (0, 1):
        x, j, y = load_part('learn', i)
        counts.append(np.bincount(j, minlength=len(POS)).tolist())
        for k in range(len(POS)):
            mask = (j == k)
            xi = x[mask]
            g[k] += xi.T @ xi
            h[k] += xi.T @ y[mask]
    return g, h, counts


def errors(dev, w):
    return [float(np.mean((apply(x, j, w) - y)**2)) for x, j, y in dev]


def fit():
    g, h, counts = accumulate()
    dev = [load_part('dev', i) for i in (0, 1)]
    selected, scores, rows = {}, {}, []
    for name, gram, rhs in [('pooled', g.sum(0), h.sum(0)), ('bypos', g, h)]:
        trials = []
        for lam in GRID:
            w = np.linalg.solve(gram + lam * np.eye(g.shape[-1]), rhs)
            mse = errors(dev, w)
            trials.append((float(np.mean(mse)), lam, mse, w))
        best, opt, per_domain, w = min(trials, key=lambda t: (t[0], t[1]))
        selected[name] = w
        scores[name] = dict(ridge=opt, mse=per_domain, mean=best)
        for err, lam, pair, _ in trials:
            rows.append(dict(method=name, ridge=lam, dev0=pair[0], dev1=pair[1],
                             mean=err, chosen=int(lam == opt)))

    old = errors(dev, np.load(ORIGINAL))
    scores['original'] = dict(mse=old, mean=float(np.mean(old)))
    np.savez(ARCHIVE, pos=POS, **selected)
    coefficients.cache_clear()
    # Compare the exported forecasts for three encodings of the future.
    for x, j, _ in dev:
        history, pre, pos = x[:, :N], x[:, N:2*N], x[:, -1]
        targets = [apply(x, j, w) for w in selected.values()]
        for aux in (history, np.column_stack((history, -history)),
                    np.column_stack((history, np.full_like(history, np.nan)))):
            for got, want in zip(predict(aux, pre, pos), targets):
                np.testing.assert_array_equal(got, want)
    write('history_grid', rows)
    hashes = {f.name: sha256(f.read_bytes()).hexdigest() for f in (ORIGINAL, ARCHIVE)}
    info = dict(scores=scores, sha256=hashes, pos=POS.tolist(), learn_counts=counts,
                dev_counts=[len(x) for x, _, _ in dev], prefix_equivalence=True)
    (OUT / 'history_dev.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    return coefficients()


if __name__ == '__main__':
    fit()
    print((OUT / 'history_dev.json').read_text(encoding='utf8'))
