"""Two direct projections of a single bank, anchored at different histories."""
from functools import lru_cache
from itertools import product
from math import exp, log
from pathlib import Path
import os
import sys
import time

for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'

import numba as nb
import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.special import softmax

nb.set_num_threads(min(8, nb.config.NUMBA_NUM_THREADS))
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent / 'work'
N = H = 96
ALPHA = 0.05
PARAMS = list(product((.92, 1., 1.08), (.92, 1., 1.08), (.65, .90), (1., 1.5)))
CUTS = (0, 32, 64, H)
GRID = [(q, t) for q in PARAMS for t in CUTS]
SPLITS = ('cal', 'test', 'altcal', 'shift')
LEGACY = ('history', 'bank', 'point', 'mid')
KEYS = LEGACY + ('common_point', 'common_mid')


@lru_cache(None)
def ridge_weight():
    w = np.load(ROOT.parent/'weights'/'history.npy')
    if w.shape != (2*N+1,H) or not np.all(np.isfinite(w)):
        raise ValueError('invalid history weights')
    return w


def ridge(a, pre, pos):
    return np.column_stack([a[:, :N], pre, pos])@ridge_weight()


@lru_cache(None)
def model(q, sign):
    f1, f2, rho, ns = q
    w = 2*np.pi*np.array([1.15*f1, 1.61*f2])
    zeta = np.array([.045, .065])
    A = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.diag(w*w), -np.diag(2*zeta*w)]])
    D = np.zeros((4, 4))
    g = np.sqrt(4*zeta*w**3)
    D[2:, 2:] = np.outer(g, g)*np.array([[1, sign*rho], [sign*rho, 1]])
    P = solve_continuous_lyapunov(A, -D)
    F = expm(A/32)
    Q = P-F@P@F.T
    return F, (Q+Q.T)/2, (P+P.T)/2, .18*ns, .12*ns


def plans(pos, post):
    """One-measurement-at-a-time gains and innovation precisions, known geometry."""
    F, Q, P, sa, sr = [np.array(a) for a in zip(*(model(q, 1) for q, _ in GRID))]
    flip = np.array([model(q, -1)[1] for q, _ in GRID])
    cut = np.array([t for _, t in GRID])
    shape = (len(GRID), 2*N+H)
    K = np.empty((*shape, 4))
    V = np.empty(shape)
    for t in range(N+H):
        if t:
            P = F@P@F.transpose(0, 2, 1)+np.where((t < N+cut)[:, None, None], Q, flip)
        for j in range(2 if t < N else 1):
            i = 2*t+j if t < N else N+t
            h = np.array([1., pos if t < N else post, 0., 0.]) if j == 0 else np.array([0., 1., 0., 0.])
            c = P@h
            v = c@h+(sa if j == 0 else sr)**2
            V[:, i] = 1/v
            K[:, i] = c/v[:, None]
            P = P-K[:, i, :, None]*c[:, None, :]
            P = (P+P.transpose(0, 2, 1))/2
    assert np.isfinite(K).all() and V.min() > 0
    compact = F[:, [0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 0, 1, 2, 3, 2, 3]].copy()
    return compact, K, V, np.log(V)


@lru_cache(maxsize=6)
def geometry(pos):
    return plans(pos, pos), plans(pos, -pos)


@nb.njit(cache=True, parallel=True)
def prefix(a, pre, pos, F, K, V, L):
    """Only 36 distinct prefix paths. Retain position/velocity state and log weight."""
    count = F.shape[0]//4
    initial = np.empty((len(a), count, 5))
    pred = np.empty((len(a), count, H))
    for i in nb.prange(len(a)*count):
        r = i//count
        k = i % count
        j = 4*k
        x, y, v, u, w = 0., 0., 0., 0., 0.
        f = F[j]
        for t in range(N):
            if t > 0:
                x, v = f[0]*x+f[4]*v, f[2]*x+f[6]*v
                y, u = f[1]*y+f[5]*u, f[3]*y+f[7]*u
            for m in range(2):
                l = 2*t+m
                e = pre[r, t]-y if m else a[r, t]-x-pos*y
                w += .5*(L[j, l]-e*e*V[j, l])
                x += K[j, l, 0]*e
                y += K[j, l, 1]*e
                v += K[j, l, 2]*e
                u += K[j, l, 3]*e
        initial[r, k, 0] = x
        initial[r, k, 1] = y
        initial[r, k, 2] = v
        initial[r, k, 3] = u
        initial[r, k, 4] = w
        for t in range(H):
            y, u = f[1]*y+f[5]*u, f[3]*y+f[7]*u
            pred[r, k, t] = y
    return initial, pred


@nb.njit(cache=True, parallel=True)
def update(a, initial, post, F, K, V, L):
    count = F.shape[0]
    means = np.empty((len(a), count, H))
    logs = np.empty((len(a), count, H+1))
    for i in nb.prange(len(a)*count):
        r = i//count
        j = i % count
        f = F[j]
        x, y, v, u, w = initial[r, j//4]
        logs[r, j, 0] = w
        for t in range(H):
            x, v = f[0]*x+f[4]*v, f[2]*x+f[6]*v
            y, u = f[1]*y+f[5]*u, f[3]*y+f[7]*u
            k = 2*N+t
            e = a[r, t+N]-x-post*y
            w += .5*(L[j, k]-e*e*V[j, k])
            x += K[j, k, 0]*e
            y += K[j, k, 1]*e
            v += K[j, k, 2]*e
            u += K[j, k, 3]*e
            means[r, j, t] = y
            logs[r, j, t+1] = w
    return means, logs


@nb.njit(cache=True, inline='always')
def anchored_action(mean, lo, hi, anchor):
    if hi < lo:
        return anchor, anchor
    lower, upper = min(2*(hi-anchor), 0.), max(2*(lo-anchor), 0.)
    return anchor+min(upper, max(lower, mean-anchor)), anchor+(lower+upper)*.5


@nb.njit(cache=True, parallel=True)
def project(means, logs, b, common):
    count = means.shape[2]
    bank, point, mid = np.empty_like(b), np.empty_like(b), np.empty_like(b)
    cp, cm = np.empty_like(b), np.empty_like(b)
    for r in nb.prange(len(b)):
        alive = np.ones(count, np.bool_)
        x = logs[r, 0]
        peak = np.max(x)
        threshold = peak+np.log(ALPHA*np.mean(np.exp(x-peak)))
        for j in range(count):
            if x[j] <= threshold:
                alive[j] = False
        for t in range(H):
            peak = np.max(logs[r, t+1])
            total, value = 0., 0.
            for j in range(count):
                weight = exp(logs[r, t+1, j]-peak)
                total += weight
                value += weight*means[r, t, j]
            threshold = peak+log(total/count)+log(ALPHA)
            lo, hi = np.inf, -np.inf
            for j in range(count):
                if logs[r, t+1, j] <= threshold:
                    alive[j] = False
                if alive[j]:
                    mu = means[r, t, j]
                    lo, hi = min(lo, mu), max(hi, mu)
            mean = value/total
            bank[r, t] = mean
            point[r, t], mid[r, t] = anchored_action(mean, lo, hi, b[r, t])
            cp[r, t], cm[r, t] = anchored_action(mean, lo, hi, common[r, t])
    return bank, point, mid, cp, cm


def infer(a, pre, pos):
    """Inputs are fixed-position batches [B,192], [B,96] plus scalar nominal position."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    pre = np.ascontiguousarray(pre, dtype=np.float64)
    if a.shape != (len(pre), N+H) or pre.shape != (len(pre), N):
        raise ValueError('expected [B,192] auxiliary, [B,96] target prefix')
    if not (np.isfinite(a).all() and np.isfinite(pre).all() and 0 <= pos <= 1):
        raise ValueError('non-finite signal or position out of bounds')
    pos = float(pos)
    old, other = geometry(pos)
    initial, pred = prefix(a, pre, pos, *old)
    # Reproduce the original 144-column summation order exactly.
    weights = softmax(np.repeat(initial[:, :, 4], 4, axis=1), axis=1)
    b = np.einsum('bi,bit->bt', weights, np.repeat(pred, 4, axis=1))
    common = ridge(a, pre, np.full(len(a), pos))
    m1, l1 = update(a, initial, pos, *old)
    m2, l2 = update(a, initial, -pos, *other)

    def combine(x, y):
        return np.ascontiguousarray(np.concatenate([x, y], axis=1).transpose(0, 2, 1))

    return (b, *project(combine(m1, m2), combine(l1, l2), b, common))


def predict(a, pre, pos):
    if pos.shape != (len(a),) or not np.isfinite(pos).all():
        raise ValueError('expected one nominal position per trajectory')
    out = {k: np.empty((len(a), H)) for k in KEYS}
    for p in np.unique(pos):
        ids = np.flatnonzero(pos == p)
        for start in range(0, len(ids), 96):
            ix = ids[start:start+96]
            for key, value in zip(KEYS, infer(a[ix], pre[ix], p)):
                out[key][ix] = value
    return out


def run(name):
    if name not in SPLITS:
        raise ValueError(name)
    start = time.perf_counter()
    with np.load(WORK/f'{name}.npz') as f:
        scores = predict(f['a'], f['pre'], f['pos'])
    assert all(np.isfinite(x).all() for x in scores.values())
    path = WORK/f'phys_{name}.npz'
    tmp = WORK/f'phys_{name}_building.npz'
    np.savez(tmp, **scores)
    tmp.replace(path)
    print(name, scores['history'].shape, round(time.perf_counter()-start, 3), flush=True)


if __name__ == '__main__':
    for name in sys.argv[1:] or SPLITS:
        run(name)
