"""CPU double precision paired check of the prefix statistic. No test labels."""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

from pathlib import Path
import time
import numpy as np
from scipy.special import logsumexp, expit
from scipy.stats import spearmanr
from pool_window import save, weights

SOURCE = Path(__file__).resolve().parent.parent/"resoss_epoch"/"out"
TASKS = ("Digits", "Wisconsin", "Diabetes")
BASE = (.06, .03, .003)
P, K, B, H, BETA = 16, 16, 16, 16, .9
U, W, _ = weights(K)


def pieces(params, d):
    return (params[:, :d*H].reshape(-1, d, H),
            params[:, d*H:].reshape(len(params), H+1, -1))


def forward(x, params):
    a, b = pieces(params, x.shape[-1])
    h = np.tanh(x@a)
    return h, h@b[:, :-1] + b[:, -1:, :]


def gradient(task, x, y, params):
    h, z = forward(x, params)
    q = pieces(params, x.shape[-1])[1]
    if task == 0:
        p = np.exp(z - z.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
    elif task == 1:
        p = expit(z)
    else:
        p = z
    d = (p-y) / x.shape[-2]
    g1 = x.swapaxes(1, 2) @ ((d @ q[:, :-1].swapaxes(1, 2))*(1-h*h))
    g2 = np.concatenate((h.swapaxes(1, 2)@d, d.sum(1, keepdims=True)), axis=1)
    return np.concatenate([a.reshape(len(a), -1) for a in (g1, g2)], axis=1)


def evaluate(task, x, y, params):
    z = forward(x[None], params)[1]
    if task == 2:
        risk = .5*((z-y)**2).mean()
        mix = .5*((z.mean(0)-y)**2).mean()
        np.testing.assert_allclose(risk-mix, .5*z.var(0).mean(), rtol=0, atol=1e-14)
    else:
        if task == 0:
            lp = (z*y).sum(2)-logsumexp(z, axis=2)
        else:
            lp = -np.logaddexp(0, (1-2*y)*z)[:, :, 0]
        risk = -lp.mean()
        mix = np.log(len(params))-logsumexp(lp, axis=0).mean()
    return risk, risk-mix


def plans(size, epochs, paths, key):
    rng = np.random.default_rng(key)
    arr = rng.permuted(np.broadcast_to(np.arange(size), (epochs, paths, size)), axis=2)
    return arr.reshape(epochs, paths, -1, B).transpose(0, 2, 1, 3)


def epoch(task, x, y, state, ids, rate):
    p, v = state
    mean = np.zeros((ids.shape[1], p.shape[1]))
    for idx in ids:
        mean += p
        g = gradient(task, x[idx], y[idx], p)
        v = BETA*v-rate*g
        p = p+v
    return (p, v), mean/len(ids)


def z(state):
    return state[0] + BETA/(1-BETA)*state[1]


def prefix(task, r):
    with np.load(SOURCE/f"data_{task}_{r}.npz") as f:
        x, y, init = f["x"], f["y"], f["s"][:1]
    assert x.dtype == y.dtype == init.dtype == np.float64
    base = BASE[task]
    pre = plans(len(x), 7, 1, [73431, task, r])
    measured = plans(len(x), 1, P, [73432, task, r])[0]
    common = init, np.zeros_like(init)
    for ids in pre[:6]:
        common = epoch(task, x, y, common, ids, base)[0]
    records = []
    for level, rate in enumerate((base/10, base)):
        previous = epoch(task, x, y, common, pre[6], rate)[0]
        state, means = epoch(task, x, y, previous, measured, rate)
        den = len(measured)*rate/(1-BETA)
        edge = (z(previous)-z(state))/den
        scale = np.linalg.norm((z(common)-2*z(previous)+z(state)[0])/den)
        residual = edge - gradient(task, x[None], y[None], means)
        raw = np.linalg.norm(residual[0])
        sigma = np.sqrt(residual.var(axis=0, ddof=1).sum())
        # Extra permutations are diagnostic only, no branch uses their endpoints.
        row = dict(task=TASKS[task], split=r, level=level, rate=rate, leak=raw,
                   scale=scale, ratio=raw/scale, centered=sigma,
                   common_sq=np.mean((residual**2).sum(1))-sigma**2)
        records.append((row, tuple(a[:1].copy() for a in state)))
    return records


def paired(task, r, records):
    with np.load(SOURCE/f"data_{task}_{r}.npz") as f:
        x, y, xv, yv = (f[k] for k in ("x", "y", "xv", "yv"))
    future = plans(len(x), K, P, [73433, task, r])
    rates = np.array([BASE[task]/10, BASE[task]])
    rows = []
    for info, start in records:
        for level, rate in enumerate(rates):
            state = start
            bars = []
            for ids in future:
                state, mean = epoch(task, x, y, state, ids, rate)
                bars.append(mean)
            vals = []
            for win in (U, W):
                params = np.einsum("j,jpq->pq", win, bars)
                risk, gap = evaluate(task, xv, yv, params)
                assert np.isfinite(risk) and gap > 1e-14
                vals.extend((risk, gap))
            ru, gu, rw, gw = vals
            rows.append(dict(**info, future=level, rate_future=rate, ru=ru, gu=gu,
                             rw=rw, gw=gw, r=gw/gu, delta_risk=rw-ru))
    return rows


def summarize(rows):
    counts, corr = [], []
    for task in TASKS:
        local = [a for a in rows if a["task"] == task]
        matched = [a for a in local if a["future"] == a["level"]]
        def by(name):
            return np.array([a[name] for a in matched]).reshape(-1, 2)
        rate_wins = np.diff(by("r"), axis=1).ravel() > 0
        result = dict(task=task, splits=len(rate_wins), larger_r=int(rate_wins.sum()))
        for field in ("leak", "ratio", "centered"):
            larger = np.diff(by(field), axis=1).ravel() > 0
            result["larger_"+field] = int(larger.sum())
            result["correct_"+field] = int((larger == rate_wins).sum())
        for level in (0, 1):
            sub = [a for a in local if a["level"] == level]
            r = np.array([a["r"] for a in sub]).reshape(-1, 2)
            result["larger_r_same_start_"+str(level)] = int((r[:, 1] > r[:, 0]).sum())
            entry = dict(task=task, lr=next(a["rate"] for a in sub),
                         median_r=np.median(r[:, level]), kay_wins=int((r[:, level]<1).sum()),
                         risk_wins=int((by("delta_risk")[:, level]<0).sum()))
            for field in ("leak", "ratio", "centered"):
                a = by(field)[:, level]
                entry["median_"+field] = np.median(a)
                entry["rho_"+field] = spearmanr(a, r[:, level]).statistic
            corr.append(entry)
        counts.append(result)
        print(result, flush=True)
    save("pool_leak_mlp_counts", counts)
    save("pool_leak_mlp_rank", corr)


def check():
    # Directional gradient check, then an independent batch loop for one epoch.
    rng = np.random.default_rng(6254)
    for task in range(3):
        with np.load(SOURCE/f"data_{task}_500.npz") as f:
            x, y, p = f["x"], f["y"], f["s"][:1]
        vec = rng.standard_normal(p.shape)
        vec /= np.linalg.norm(vec)
        delta = 1e-5
        loss = lambda a: evaluate(task, x, y, a)[0]
        direct = (loss(p+delta*vec)-loss(p-delta*vec))/(2*delta)
        np.testing.assert_allclose((gradient(task, x[None], y[None], p)*vec).sum(),
                                   direct, rtol=1e-5, atol=1e-9)
        start = p, np.zeros_like(p)
        ids = plans(len(x), 1, P, [675, task])[0]
        end, avg = epoch(task, x, y, start, ids, BASE[task])
        seq = start
        total = np.zeros_like(p)
        for j in ids:
            step = seq[0]
            g = gradient(task, x[j[:1]], y[j[:1]], step)
            total += g
            vel = BETA*seq[1]-BASE[task]*g
            seq = step+vel, vel
        np.testing.assert_allclose((z(start)-z(end)[:1])*(1-BETA)/BASE[task],
                                   total, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(end[0][:1], seq[0], atol=1e-12)


if __name__ == "__main__":
    check()
    t = time.perf_counter()
    records = {(task, r):prefix(task, r) for task in range(3) for r in range(500, 520)}
    save("pool_leak_mlp_prefix", [a for pair in records.values() for a, _ in pair])
    rows = []
    for (task, r), pair in records.items():
        rows.extend(paired(task, r, pair))
        if r % 5 == 4:
            print(task, r, round(time.perf_counter()-t, 1), flush=True)
    save("pool_leak_mlp", rows)
    summarize(rows)
