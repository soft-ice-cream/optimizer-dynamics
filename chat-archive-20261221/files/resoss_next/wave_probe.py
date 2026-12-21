"""Exploratory real waveform test of phase transport across a partial-band gap.
No neural networks. All class labels are hidden during evaluation except for
the explicitly labeled oracle. All estimates predict the final clean complex
phasor at the end of the gap after removal of the known nominal rotation.
"""
import csv
import math
from pathlib import Path
import numpy as np

B, H, SIGMA = 32, 64, 1.
LENS = (128, 512, 1024)
SPLITS = dict(fit=3000, gate=3000, val=3000, test=6000)  # per regime
COSTS = np.geomspace(1, 1024, 61)
BUDGET = .005  # leave room under a 1% held-out tolerance
W = 2*np.pi/16
N = max(LENS)
E = np.exp(-1j * W * np.arange(B)[:, None] * np.arange(1, 3)[None, :]) * (2/B)


def observations(seed, count, locked):
    # Independent split, no support outside times 1..N+H for every sequence.
    rng = np.random.default_rng(seed)
    chunks = []
    for start in range(0, count, 200):
        m = min(count-start, 200)
        w = rng.normal(0, .04, size=(2, m, N+H)).cumsum(-1)
        offsets = rng.uniform(0, 2*np.pi, size=(2, m, 1))
        drift = W * np.arange(N+H)
        phi1 = drift + w[0] + offsets[0]
        # Both regimes have independent, uniform initial phases.
        phi2 = 2*(drift + w[0 if locked else 1]) + offsets[1]
        x = np.cos(phi1) + rng.standard_normal(phi1.shape) * SIGMA
        x[:, :N] += np.cos(phi2[:, :N])
        z = x.reshape(m, -1, B) @ E
        # Demodulated target at the last observed time of the lower band.
        y = np.exp(1j * (phi2[:, -1]-2*drift[-1]))
        # Counterfactual only for locked test examples. Exactly the same visible
        # noisy input, but the hidden upper band starts an independent walk
        # from its last true phase as soon as it disappears. Never used to fit.
        broken = 2*(w[0,:,N-1] + w[1,:,-1] - w[1,:,N-1]) + offsets[1,:,0]
        chunks.append((z[:, :N//B, 0], z[:, :N//B, 1], z[:, -1, 0], y, np.exp(1j*broken)))
    return tuple(np.concatenate(parts) for parts in zip(*chunks))


def design(data, length):
    z1, z2, znow, y, _ = data
    a, b = z1[:, -length//B:], z2[:, -length//B:]
    unit = lambda z: z / np.maximum(abs(z), 1e-8)
    q = unit(a)**2 * unit(b).conj()
    # Candidate history features transport the observed angular offset from
    # each complete block to the currently available lower-band phasor.
    aligned = unit(znow[:, None])**2 * q.conj()
    score = abs(q.mean(axis=1))
    return b, np.hstack((b, aligned)), score, y


def ridge(x, y):
    return np.linalg.solve(x.conj().T @ x + .001*len(x)*np.eye(x.shape[1]), x.conj().T @ y)


def moments(y0, d, target):
    error = target - y0
    return np.column_stack((abs(error)**2, (error*d.conj()).real, abs(d)**2))


def ratio_confidence(method, anchor):
    # Delta method, independent sequences, paired per-sequence MSEs.
    r = method.mean()/anchor.mean()
    u = (method-r*anchor)/anchor.mean()
    se = u.std(ddof=1) / np.sqrt(len(u))
    return float(r), float(r-1.96*se), float(r+1.96*se)


def run(observed, length):
    # Index 0 = locked, 1 = independent. Labels ONLY for training, calibration,
    # subgroup reporting, and the explicitly privileged oracle row.
    ds = {k: [design(s, length) for s in v] for k, v in observed.items()}
    x0 = np.vstack([v[0] for v in ds["fit"]])
    y0 = np.concatenate([v[3] for v in ds["fit"]])
    coef0 = ridge(x0, y0)
    coef1 = ridge(ds["fit"][0][1], ds["fit"][0][3])
    obs = {}
    for split in ["gate", "val", "test"]:
        obs[split] = []
        for b, features, score, y in ds[split]:
            base = b @ coef0
            d = features @ coef1 - base
            obs[split].append((score, moments(base, d, y)))
    def errors(vals, alpha):
        return vals[:,0] - 2*alpha*vals[:,1] + alpha**2 * vals[:,2]
    def gated(bins):
        pooled = np.concatenate([x[0] for x in obs["gate"]])
        edges = np.quantile(pooled, np.arange(1, bins)/bins)
        def indices(x):
            return np.searchsorted(edges, x)
        sums = []
        for s, v in obs["gate"]:
            result = np.zeros((bins, 3))
            np.add.at(result, indices(s), v)
            sums.append(result/len(s))
        # Estimate optimal gate using training moments. Choose cost on val only.
        options = []
        for cost in COSTS:
            m = sums[0] + cost*sums[1]
            coefs = np.clip(m[:,1] / (m[:,2]+1.e-10), 0, 1)
            losses = [errors(v, coefs[indices(s)]).mean() for s, v in obs["val"]]
            if losses[1] <= (1+BUDGET)*obs["val"][1][1][:,0].mean():
                options.append((sum(losses), cost, coefs))
        base_loss = sum(v[:,0].mean() for _, v in obs["val"])
        options.append((base_loss, np.inf, np.zeros(bins)))
        _, cost, coefs = min(options, key=lambda item: item[0])
        return [coefs[indices(s)] for s, _ in obs["test"]], cost

    test = obs["test"]
    candidates = {"base": ([0., 0.], None), "always": ([1., 1.], None),
                  "fixed": gated(1), "slow_phase": gated(6),
                  "known_label": ([1., 0.], None)}
    result, raw, surprise = [], {}, {}
    b, features, _, _ = ds['test'][0]
    b0 = b @ coef0
    d0 = features @ coef1 - b0
    alt = observed["test"][0][-1]
    for name, (a, cost) in candidates.items():
        raw[name] = [errors(v, alpha) for (_,v), alpha in zip(test, a)]
        lock, ind = raw[name]
        r, lo, hi = ratio_confidence(ind, raw["base"][1])
        rec = dict(context=length, model=name, cost=cost, mse_lock=lock.mean(),
                   mse_ind=ind.mean(), balanced=(lock.mean()+ind.mean())/2,
                   independent_ratio=r, lo95=lo, hi95=hi,
                   mean_gate_lock=np.mean(a[0]), mean_gate_ind=np.mean(a[1]))
        if name != 'known_label':
            surprise[name] = abs(alt - b0 - a[0]*d0)**2
            sr, slo, shi = ratio_confidence(surprise[name], surprise['base'])
            rec.update(break_mse=surprise[name].mean(), break_ratio=sr,
                       break_lo95=slo, break_hi95=shi)
        result.append(rec)
    for rec in result:
        group = raw[rec["model"]]
        ratios = ratio_confidence(group[0], raw["fixed"][0])
        rec.update(dict(zip(["lock_vs_fixed","lock_vs_fixed_lo95","lock_vs_fixed_hi95"], ratios)))
        # Paired balanced risk contrast, equal sample sizes in the two groups.
        base = raw["fixed"]
        rat = sum(a.mean() for a in group) / sum(a.mean() for a in base)
        se = math.sqrt(sum((a-rat*b).var(ddof=1)/len(a) for a,b in zip(group,base))) / sum(a.mean() for a in base)
        rec.update(bal_vs_fixed=rat, bal_vs_fixed_lo95=rat-1.96*se, bal_vs_fixed_hi95=rat+1.96*se)
    return result


if __name__ == "__main__":
    data = {key: [observations(7391+2*i+j, count, j == 0) for j in [0, 1]]
            for i, (key, count) in enumerate(SPLITS.items())}
    rows = []
    for length in LENS:
        rows.extend(run(data, length))
    print("context | method | locked MSE | ind MSE | balanced | ind/base (95% upper) | balanced/fixed [95%] | g_lock,g_ind")
    for r in rows:
        print(("{context:4} {model:12s} {mse_lock:.5f} {mse_ind:.5f} {balanced:.5f} "
               "{independent_ratio:.4f} ({hi95:.4f}) {bal_vs_fixed:.4f} "
               "[{bal_vs_fixed_lo95:.4f},{bal_vs_fixed_hi95:.4f}] "
               "{mean_gate_lock:.3f},{mean_gate_ind:.3f}").format(**r),
              'break/base', round(r.get('break_ratio', float('nan')),4))
    with Path(__file__).with_name("wave_probe.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
