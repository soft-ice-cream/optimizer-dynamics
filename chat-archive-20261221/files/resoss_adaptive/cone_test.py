"""Paired low-label experiment for the bounded angular integral. No GPU and no multiprocessing."""
from common import ROOT, np, time, save, record, ci
import cone
import learn_integral as li
from orbit_test import SETTINGS
from paired_stats import choices, adjust
from scipy.stats import ttest_1samp, binomtest


REPS = 16
BUDGETS = (64, 384, 3840)
TRAINED = ("free",)+cone.LAWS
STATICS = ("analytic", "fast", "basic", "initial")
PATH = ROOT/"cone"
N0, N1 = 8192, 16384


def train(i, j):
    _, eps, lam, _ = SETTINGS[i]
    seed = 910000000+i*3000000+j*100000
    x = li.paths(max(BUDGETS), seed+1000, eps, lam, "raw")[:, 0]
    y = li.score(x, eps, lam)
    c = li.coordinates(x, eps, lam)
    raw, shaped = li.features(c), cone.variables(c)
    assert np.array_equal(raw[1], shaped[0])
    models, timing = {}, {}
    order = np.random.default_rng(seed+10)
    for size in BUDGETS:
        for law in order.permutation(TRAINED):
            tic = time.perf_counter()
            z = raw if law == "free" else shaped
            subset = tuple(q[:size] for q in z)
            if law == "free":
                model = li.train(subset, y[:size], seed+5000)
            else:
                model = cone.fit(subset, y[:size], seed+5000, str(law))
            key = str(law)+"_"+str(size)
            models[key] = model
            timing[key] = time.perf_counter()-tic
    if j == 0:
        bank = {}
        for key, fit in models.items():
            for k in ("mx", "sx"):
                bank[key+"__"+k] = fit[k]
            for a, w in enumerate(fit["w"]):
                bank[key+"__w"+str(a)] = w
        np.savez_compressed(PATH/f"models_{SETTINGS[i][0]}.npz", **bank)
    return models, timing


def evaluate(x, eps, lam, models):
    c = li.coordinates(x, eps, lam)
    raw, shaped = li.features(c), cone.variables(c)
    result = dict(analytic=li.score(x, eps, lam), fast=li.integrate(c), basic=li.basic(raw), initial=cone.start(shaped))
    for key, model in models.items():
        result[key] = li.forward_net(raw, model) if key.startswith("free") else cone.predict(shaped, model)
    return result


def metrics(pred, teacher):
    wt = abs(teacher)**2
    dot = (pred*teacher.conj()).real
    scale = abs(pred)*abs(teacher)
    cosine = np.divide(dot, scale, out=np.zeros_like(dot), where=scale > 0.)
    numerator = np.sum(abs(pred-teacher)**2)
    mse = numerator / wt.sum()
    ang = np.sum(wt*(1.-np.clip(cosine, -1, 1)))/wt.sum()
    joint = 1.-dot.sum()/np.sqrt(np.sum(abs(pred)**2)*wt.sum())
    return mse, ang, np.maximum(joint, 0.)


def run_one(i, j):
    tic = time.perf_counter()
    name, eps, lam, n = SETTINGS[i]
    seed = 910000000+i*3000000+j*100000
    dest = PATH/f"{name}_{j:02d}.npz"
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            assert int(f["seed"]) == seed and f["pred1"].shape == (N1, 16)
        return
    models, timing = train(i, j)
    keys = list(STATICS)+[law+"_"+str(size) for size in BUDGETS for law in TRAINED]
    payload = dict(keys=keys, seed=seed, times=[timing.get(key, 0.) for key in keys])
    for on, total in enumerate((N0, N1)):
        x = li.hs.measured(total, seed+30000-on*10000, eps, False, bool(on), lam)
        rows = []
        for block in np.array_split(x, total//4096):
            scores = evaluate(block, eps, lam, models)
            rows.append(np.column_stack([scores[key] for key in keys]))
        Y = np.concatenate(rows)
        assert np.isfinite(Y).all()
        rng = np.random.default_rng(seed+40000+on*10000)
        phases = np.exp(2j*np.pi*rng.random((total//n, 100, n)))
        phases[:, 0] = 1.
        payload[f"rank{on}"] = choices(Y, n, phases)[:, 0]
        if on:
            payload["pred1"] = Y
            high = li.reduce_cells(li.components(x[:256], eps), "split")
            payload["dense"] = li.project_cells(high, eps, lam, points=8, directions=96)
    payload["elapsed"] = time.perf_counter()-tic
    np.savez_compressed(dest, **payload)
    print(name, j, round(payload["elapsed"], 2), flush=True)


def summarize():
    seeds, stats, diffs, refine = [], [], [], []
    for name, eps, lam, n in SETTINGS:
        means = {}
        for j in range(REPS):
            with np.load(PATH/f"{name}_{j:02d}.npz", allow_pickle=False) as f:
                keys = list(f["keys"])
                p = f["pred1"]
                teacher = p[:, keys.index("analytic")]
                dense = f["dense"]
                a, b = f["rank0"], f["rank1"]
                assert a.shape == (N0//n, len(keys)) and b.shape == (N1//n, len(keys))
                assert min(a.min(), b.min()) >= 1 and max(a.max(), b.max()) <= 100
                for col, key in enumerate(keys):
                    kind, _, size = key.partition("_")
                    mse, angle, overall = metrics(p[:, col], teacher)
                    d1, d2, d3 = metrics(p[:len(dense), col], dense)
                    refine.append(dict(case=name, rep=j, key=kind, labels=size or 0, mse=d1, angle=d2, overall=d3))
                    vals = dict(mse=mse, angle=angle, overall=overall, power=(b[:, col]<=5).mean(),
                                false_positive=(a[:, col]<=5).mean(), time=f["times"][col])
                    seeds.append(dict(case=name, rep=j, key=kind, labels=size or 0, **vals))
                    for metric, value in vals.items():
                        means.setdefault((kind, int(size or 0), metric), []).append(value)
        for (kind, size, metric), arr in means.items():
            avg, lo, hi = ci(arr)
            stats.append(dict(case=name, labels=size, key=kind, metric=metric, mean=avg, low=lo, high=hi, reps=REPS))
        for size in BUDGETS:
            for kind in ("free", "tangent"):
                for metric in ("mse", "angle"):
                    d = np.array(means[kind, size, metric])-np.array(means["cone", size, metric])
                    v, lo, hi = ci(d)
                    wins = int((d>0.).sum())
                    nonzero = int((d!=0.).sum())
                    pval = ttest_1samp(d, 0.).pvalue if d.std() > 1.e-15 else float(abs(v)<1.e-15)
                    sign = binomtest(wins, nonzero, .5).pvalue if nonzero else 1.
                    diffs.append(dict(case=name, labels=size, key=kind, other="cone", metric=metric,
                        delta=v, low=lo, high=hi, wins=wins, nonzero=nonzero, p=pval, sign=sign, primary=1))
    assert adjust(diffs) == 36
    sign = [dict(p=row["sign"], primary=1) for row in diffs]
    assert adjust(sign) == 36
    for record0, record1 in zip(diffs, sign):
        record0["sign_holm"] = record1["holm"]
    save("cone_seeds", seeds)
    save("cone_stats", stats)
    save("cone_differences", diffs)
    save("cone_dense", refine)
    record("cone_run", dict(reps=REPS, labels=BUDGETS, negative=N0, positive=N1, tests=36,
                             total=(N0+N1)*REPS*len(SETTINGS)))


def run():
    PATH.mkdir(exist_ok=True)
    for j in range(REPS):
        for i in range(len(SETTINGS)):
            run_one(i, j)
    summarize()


if __name__ == "__main__":
    run()
