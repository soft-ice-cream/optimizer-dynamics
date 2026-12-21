"""Read-only numerical audit of the neural comparison, plus a portable sufficient-statistic archive."""
from cone_test import ROOT, PATH, np, li, cone, REPS, BUDGETS, SETTINGS, N0, N1, TRAINED
from common import table, record
from scipy.special import stdtr
import math


def moments(p):
    """Total reference, prediction and squared-error energy, real product, weighted angular agreement."""
    y = p[:, :1]
    a = abs(y)**2
    b = abs(p)**2
    u = y.real*p.real+y.imag*p.imag
    r = np.sqrt(a*b)
    h = np.divide(u, r, out=np.zeros_like(u), where=r>0.)
    return np.column_stack([np.full(p.shape[1], a.sum()), b.sum(0),
        ((y.real-p.real)**2+(y.imag-p.imag)**2).sum(0), u.sum(0), (a*np.clip(h,-1.,1.)).sum(0)])


def ranks(p, seed, n):
    v = p.reshape(-1, n, p.shape[1])
    beta = np.random.default_rng(seed).random((len(v), 100, n))[:, 1:]*2*np.pi
    reference = v.real.sum(1)
    # Independent real-valued form of the complex multiplication.
    shuffled = np.cos(beta)@v.real.copy()-np.sin(beta)@v.imag.copy()
    return 1+(shuffled >= reference[:, None]).sum(1)


def extract():
    compact = {}
    errs = []
    for i, (name, eps, lam, n) in enumerate(SETTINGS):
        data = []
        for j in range(REPS):
            with np.load(PATH/f"{name}_{j:02d}.npz", allow_pickle=False) as f:
                s = 910000000+i*3000000+j*100000
                assert int(f["seed"]) == s
                keys = list(f["keys"])
                if j == 0:
                    order = keys
                assert order == keys and keys[0] == "analytic"
                p, a, b = f["pred1"], f["rank0"], f["rank1"]
                assert p.shape == (N1, len(keys)) and a.shape == (N0//n, len(keys))
                assert np.array_equal(b, ranks(p, s+50000, n))
                if j == 0:
                    x = li.hs.measured(512, s+20000, eps, False, True, lam)
                    neg = li.hs.measured(N0, s+30000, eps, False, False, lam)
                    for size in BUDGETS:
                        for law in TRAINED:
                            m = cone.restore(name, size, law)
                            col = keys.index(f"{law}_{size}")
                            errs.append(abs(m(x)-p[:len(x), col]).max())
                            assert np.array_equal(a[:, col], ranks(m(neg)[:, None], s+40000, n)[:, 0])
                data.append((moments(p), a, b))
        compact[name+"_keys"] = order
        for tag, values in zip(("moments", "rank0", "rank1"), zip(*data)):
            compact[name+"_"+tag] = np.stack(values)
    assert max(errs) < 1.e-11
    np.savez_compressed(ROOT/"cone_compact.npz", **compact)
    return max(errs)


def holm(p):
    ids = np.argsort(p)
    q = np.empty_like(p)
    q[ids] = np.minimum(1., np.maximum.accumulate(p[ids]*(len(p)-np.arange(len(p)))))
    return q


def check():
    """Recompute the reported metrics and both multiplicity corrections from the compact archive."""
    vals = {}
    with np.load(ROOT/"cone_compact.npz", allow_pickle=False) as f:
        for name, *_ in SETTINGS:
            t, b, e, u, cos = np.moveaxis(f[name+"_moments"], -1, 0)
            a = (f[name+"_rank0"] <= 5).mean(1)
            p = (f[name+"_rank1"] <= 5).mean(1)
            metrics = dict(mse=e/t, angle=1.-cos/t, overall=1.-u/np.sqrt(t*b), false_positive=a, power=p)
            for i, key in enumerate(f[name+"_keys"]):
                k, _, n = key.partition("_")
                for m, q in metrics.items():
                    vals[(name, n or "0", k, m)] = q[:, i]
    err = []
    for r in table("cone_stats"):
        if r["metric"] != "time":
            s = vals[r["case"], r["labels"], r["key"], r["metric"]]
            err.append(abs(s.mean()-float(r["mean"])))
    rows = table("cone_differences")
    assert len(rows) == 36
    t = []; signs = []
    for r in rows:
        d = vals[r["case"], r["labels"], r["key"], r["metric"]]-vals[r["case"], r["labels"], "cone", r["metric"]]
        err.append(abs(d.mean()-float(r["delta"])))
        t.append(2*stdtr(REPS-1, -abs(d.mean())*np.sqrt(REPS)/d.std(ddof=1)))
        n = int((d != 0).sum())
        count = min(int((d>0.).sum()), int((d<0.).sum()))
        signs.append(min(1., 2*sum(math.comb(n, k) for k in range(count+1))/2**n))
    for key, values in (("holm", t), ("sign_holm", signs)):
        err.append(abs(holm(np.array(values))-np.array([float(r[key]) for r in rows])).max())
    assert max(err) < 1.e-10
    return max(err)


if __name__ == "__main__":
    restore_error = extract()
    summary_error = check()
    result = dict(restore=restore_error, stats=summary_error, positive_rank_recomputed=48,
                  negative_rank_networks=3*len(BUDGETS)*len(TRAINED), tests=36)
    print(result)
    record("cone_audit", result)
