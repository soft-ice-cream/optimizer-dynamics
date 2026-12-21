"""Independent CPU audit of validation decisions and selected network readouts.

Run python -B audit.py. No experiment or Torch imports. Only out/audit.csv is written.
All 120 grids are checked against their saved validation means and published settings.
For every split of each task/sampler pair, rerun each selected trajectory from its
saved initialization using 64-bit NumPy, for both validation seeds and the test seed.
"""
import os
for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[k] = '1'
import csv
from pathlib import Path
import numpy as np


OUT = Path(__file__).resolve().parent / 'out'
LR = ((.01, .03, .06, .12, .18), (.001, .003, .01, .03, .09),
      (.0003, .001, .003, .01, .03))
METHODS = ('last', 'end', 'mean', 'kay', 'hann', 'ramp', 'ema', 'iidlag', 'rrlag')
RULES = [('last', 1)] + [(s, k) for s in METHODS[1:] for k in (4, 8, 16)]
CHECK_SPLITS = range(500, 520)


def optimal(values):
    """Row-major minimum, breaking ties first by schedule index then by window."""
    assert values.shape == (2, 10, 25) and np.isfinite(values).all()
    cost = (values[0] + values[1]) * .5
    keys = {}
    for name in METHODS:
        ids = [i for i, rule in enumerate(RULES) if rule[0] == name]
        block = cost[:, ids]
        row, col = np.unravel_index(np.argmin(block), block.shape)
        keys[name] = (int(row), ids[col])
    common = int(np.argmin(cost[:5, RULES.index(('mean',8))]))
    for name in METHODS:
        keys[name+'_same'] = (common, RULES.index((name, 1 if name=='last' else 8)))
    return keys


def batches(task, mode, r, seed, n):
    rng = np.random.default_rng(721100010 + task*1000000 + r*100 + seed)
    assert n % 16 == 0
    if mode == 'rr':
        epochs = rng.permuted(np.tile(np.arange(n, dtype=np.int32), (32, 1)), axis=-1)
        assert np.all(np.sort(epochs, axis=1) == np.arange(n))
        return epochs.reshape(-1, 16)
    # Match the original random stream by rejecting entire invalid batches together.
    ix = rng.integers(0, n, (32*n//16, 16), dtype=np.int32)
    while True:
        repeats = np.any(np.diff(np.sort(ix, axis=1), axis=1) == 0, axis=1)
        if not np.any(repeats):
            return ix
        ix[repeats] = rng.integers(0, n, (int(repeats.sum()), 16), dtype=np.int32)


def window(method, k):
    j = np.arange(k, dtype=float)
    if method == 'mean':
        return np.full(k, 1/k)
    if method == 'kay':
        return 6*(j+1)*(k-j)/(k*(k+1)*(k+2))
    if method == 'hann':
        return (1 - np.cos(2*np.pi*(j+1)/(k+1))) / (k+1)
    if method == 'ramp':
        return 2*(j+1)/(k*(k+1))
    # Solve the KKT system directly, using explicit first differences for RR.
    C = np.vstack([np.ones(k), k-1-j])
    first = np.diff(np.eye(k+2)[:,1:-1], axis=0)
    Q = first.T @ first if method == 'rrlag' else np.eye(k)
    system = np.block([[Q, C.T], [C, np.zeros((2,2))]])
    w = np.linalg.solve(system, np.r_[np.zeros(k), 1., 0.])[:k]
    np.testing.assert_allclose(C @ w, [1, 0], atol=1e-12)
    return w


def model(w, x):
    split = 16*x.shape[1]
    u = w[:, :split].reshape(len(w), -1, 16)
    v = w[:, split:].reshape(len(w), 17, -1)
    h = np.tanh(x @ u)
    z = h @ v[:, :16] + v[:, 16:17]
    return h, z, v


def metrics(task, z, y):
    if task == 0:
        err = (np.logaddexp.reduce(z, axis=2) - (z*y).sum(axis=2)).mean(axis=1)
        score = (z.argmax(2)==y.argmax(1)).mean(1)
    elif task == 1:
        err = (np.logaddexp(0, z)-z*y).mean((1,2))
        score = ((z>0)==(y>.5)).mean((1,2))
    else:
        mse = np.square(z-y).mean((1,2))
        err, score = mse/2, np.sqrt(mse)
    return err, score


def replay(d, task, mode, r, seed, picks):
    x, y = d['x'], d['y']
    ids = sorted({i for i, _ in picks.values()})
    base = np.array([LR[task][i % 5] for i in ids])
    cosine = np.array([i>=5 for i in ids])
    theta = np.tile(d['s'][seed], (len(ids), 1)).astype(np.float64)
    vel = np.zeros_like(theta)
    seq = batches(task, mode, r, seed, len(x))
    m = len(x)//16
    beta = {k:(k*m-1)/(k*m+1) for k in (4,8,16)}
    ema = {k:theta.copy() for k in beta}
    means, ends = [], []
    for t, ind in enumerate(seq):
        if t % m == 0:
            acc = np.zeros_like(theta)
        acc += theta
        for k, b in beta.items():
            ema[k] = b*ema[k]+(1-b)*theta
        xb = x[ind]
        h, z, v = model(theta, xb)
        if task == 0:
            probs = np.exp(z-z.max(axis=2, keepdims=True))
            probs /= probs.sum(axis=2, keepdims=True)
        elif task == 1:
            probs = .5*(1+np.tanh(.5*z))
        else:
            probs = z
        residual = probs - y[ind]
        back = (residual @ v[:, :16].transpose(0,2,1))*(1-h*h)
        h1 = np.concatenate([h, np.ones_like(h[:, :, :1])], axis=2)
        g = np.hstack([(xb.T @ back).reshape(len(ids), -1),
                       (h1.transpose(0,2,1) @ residual).reshape(len(ids), -1)])/16
        factor = .01 + .99*np.cos(.5*np.pi*t/(len(seq)-1))**2
        rates = base * np.where(cosine, factor, 1.)
        vel = .9*vel-rates[:, None]*g
        theta += vel
        if (t+1) % m == 0:
            means.append(acc/m)
            ends.append(theta.copy())
    means, ends = np.asarray(means), np.asarray(ends)
    states = []
    for i, j in picks.values():
        pos = ids.index(i)
        name, k = RULES[j]
        if name == 'last':
            w = theta[pos]
        elif name == 'end':
            w = np.mean(ends[-k:, pos], axis=0)
        elif name == 'ema':
            w = ema[k][pos]
        else:
            w = window(name, k) @ means[-k:, pos]
        states.append(w)
    suffix = 't' if seed == 2 else 'v'
    _, logits, _ = model(np.stack(states), d['x'+suffix])
    scores = metrics(task, logits, d['y'+suffix])
    assert np.isfinite(scores).all()
    return dict(zip(picks, zip(*scores)))


def main():
    table = []
    nruns = 0
    for task in range(3):
        for mode in ('rr', 'iid'):
            with (OUT/f'test_{task}_{mode}.csv').open(encoding='utf8',newline='') as f:
                reported = list(csv.DictReader(f))
            rows = {(int(t['r']), t['method']):t for t in reported}
            assert len(reported) == len(rows) == 360
            for r in range(500, 520):
                with np.load(OUT/f'tune_{task}_{mode}_{r}.npz') as a:
                    val = a['val']
                    picks = optimal(val)
                    assert list(picks) == list(a['names'])
                    assert np.array_equal(a['chosen'], list(picks.values()))
                with np.load(OUT/f'data_{task}_{r}.npz') as d:
                    ix = np.r_[d['tr'], d['va'], d['te']]
                    assert np.array_equal(np.sort(ix), np.arange(len(ix)))
                    assert len(d['s'])==3 and len(np.unique(d['s'], axis=0))==3
                    if r in CHECK_SPLITS:
                        cpu = [replay(d, task, mode, r, seed, picks) for seed in range(3)]
                        nruns += 3*len(set(i for i, _ in picks.values()))
                for name, (i,j) in picks.items():
                    row = rows[r,name]
                    assert (int(row['task']),row['sampler'])==(task, mode)
                    assert int(row['K'])==RULES[j][1] and name.removesuffix('_same')==RULES[j][0]
                    assert float(row['eta'])==LR[task][i%5] and int(row['cos'])==i//5
                    err = float(row['loss'])
                    score = float(row['metric'])
                    assert np.isfinite([err,score]).all()
                    out = dict(task=task, sampler=mode, split=r, method=name,
                               grid_index=i, readout_index=j, val_loss=val[:,i,j].mean(),
                               test_loss=err, test_metric=score, val0_delta='', val1_delta='',
                               test_loss_delta='', test_metric_delta='')
                    if r in CHECK_SPLITS:
                        out.update(val0_delta=cpu[0][name][0]-val[0,i,j],
                                   val1_delta=cpu[1][name][0]-val[1,i,j],
                                   test_loss_delta=cpu[2][name][0]-err,
                                   test_metric_delta=cpu[2][name][1]-score)
                    table.append(out)
    assert len(table) == 2160
    audited = [a for a in table if a['test_loss_delta']!='']
    with (OUT/'audit.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    print('verified 120 grids, 2160 selected readouts, 60000 validation entries')
    print('CPU 64-bit training runs', nruns, 'test readouts', len(audited))
    for key in ('val0_delta','val1_delta','test_loss_delta','test_metric_delta'):
        row = max(audited, key=lambda a:abs(a[key]))
        print('max abs', key, abs(row[key]), row['task'], row['sampler'], row['method'])
        flagged = [a for a in audited if abs(a[key]) >= 1e-4]
        print('flagged at 1e-4; see precision.py',len(flagged))
        # Outside the top initial Digits rate, require the original replay tolerance.
        assert all(a['task']==0 and a['grid_index']%5==4 for a in flagged), flagged[:1]


if __name__ == '__main__':
    main()
