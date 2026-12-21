"""Pair-preserving conditional uncertainty for pool_resnet.py. No GPU or training."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp


def save(folder, name, rows):
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(folder):
    config = json.loads((folder / "prefix.json").read_text())
    assert config["rates"] == [.001, .01] and config["modes"] == [1, 2, 16]
    assert config["readouts"] == ["uniform", "kay", "single", "last", "ema"]
    assert config["K"] == config["pairs"] == 16
    logs, acc = [], []
    for j in range(config["pairs"]):
        with np.load(folder/f"pair_{j:02d}.npz") as data:
            p, y = data["logp"], data["labels"]
            if not j:
                labels = y
            np.testing.assert_array_equal(y, labels)
            assert p.shape == (2, 3, 5, len(y), 10) and np.isfinite(p).all()
            np.testing.assert_allclose(logsumexp(p, axis=-1), 0, atol=1e-12)
            logs.append(p[..., np.arange(len(y)), y])
            acc.append((p.argmax(-1) == y).mean(axis=-1))
    return config, np.stack(logs), np.stack(acc)


def intervals(q):
    low, high, one = np.quantile(q[1:], [.025, .975, .95])
    return dict(value=q[0], low=low, high=high, upper95=one)


def components(lp, a, weights):
    # lp = [branch, validation example]. Resample paired branches only.
    n = len(lp)
    r = weights @ (-lp.mean(1))
    acc = weights @ a
    shift = lp.max(0)
    prob = np.exp(lp-shift)
    mixture = []
    for group in np.array_split(weights, 1 + len(weights)//250):
        mixture.append(-(np.log(group @ prob)+shift).mean(1))
    m = np.concatenate(mixture)
    g = r-m
    # Independent check using direct log-sum-exp on the point and first bootstrap draw.
    for j in (0, 1):
        sel = np.repeat(np.arange(n), np.rint(n*weights[j]).astype(int))
        np.testing.assert_allclose(m[j], np.log(n)-logsumexp(lp[sel], axis=0).mean(), atol=1e-13, rtol=1e-12)
    assert g.min() > 1e-13 and np.isfinite(g).all()
    return dict(R=r, M=m, G=g, acc=acc)


def report(folder, draws=5000):
    config, lp, a = read(folder)
    pairs = len(lp)
    rng = np.random.default_rng(5514)
    boot = rng.multinomial(pairs, np.ones(pairs)/pairs, size=draws)
    assert (boot.max(axis=1)<pairs).all()
    weights = np.vstack((np.ones(pairs), boot))/pairs
    main, comp, check, cross, wins = [], [], [], [], []
    lr_stat = []
    for i, lr in enumerate(config["rates"]):
        ratios, stats = [], []
        for k, p in enumerate(config["modes"]):
            fields = {}
            for h, readout in enumerate(config["readouts"]):
                v = components(lp[:, i, k, h], a[:, i, k, h], weights)
                fields[readout] = v
                comp.append(dict(lr=lr, pool=p, readout=readout, **{q:x[0] for q,x in v.items()}))
            stats.append(fields)
            u, w = fields["uniform"], fields["kay"]
            ratio = w["G"]/u["G"]
            ratios.append(ratio)
            risk_diff = (lp[:, i, k, 0]-lp[:, i, k, 1]).mean(axis=1)
            np.testing.assert_allclose(risk_diff.mean(), w["R"][0]-u["R"][0], atol=1e-13)
            wins.append(dict(lr=lr, pool=p, n=len(risk_diff), wins=int((risk_diff<0).sum()),
                             min_diff=risk_diff.min(), max_diff=risk_diff.max(),
                             relative_pct=100*risk_diff.mean()/u["R"][0]))
            for var, x in {
                "r":ratio, "log_r":np.log(ratio),
                "G_single_over_last":fields["single"]["G"]/fields["last"]["G"],
                "G_U_over_last":u["G"]/fields["last"]["G"],
                **{"d"+q:w[q]-u[q] for q in u}
            }.items():
                main.append(dict(lr=lr, pool=p, metric=var, **intervals(x)))
            for n in (4, 8, 16):
                logp = lp[:n, i, k, :2]
                def gaps(q):
                    return -q.mean((0,2))+(logsumexp(q, axis=0)-np.log(len(q))).mean(1)
                g = gaps(logp)
                loo = np.stack([gaps(np.delete(logp, j, axis=0)) for j in range(n)])
                corrected = n*g-(n-1)*loo.mean(0)
                check.append(dict(lr=lr, pool=p, paths=n, G_U=g[0], G_W=g[1], r=g[1]/g[0],
                                  jack_r=corrected[1]/corrected[0] if min(corrected)>0 else None))
                if n==pairs:
                    np.testing.assert_allclose(g[1]/g[0], ratio[0], atol=1e-10, rtol=1e-10)
        jval = np.log(ratios[0])-np.log(ratios[-1])
        cross.append(dict(lr=lr, metric="J", **intervals(jval)))
        for field in ("M", "G", "R", "acc"):
            delta = stats[0]["uniform"][field] - stats[-1]["uniform"][field]
            cross.append(dict(lr=lr, metric=field+"_U_RR_minus_Pool16", **intervals(delta)))
        lr_stat.append(ratios[0])
    change = np.log(lr_stat[1])-np.log(lr_stat[0])
    cross.append(dict(lr="both", metric="log_r_RR_high_minus_low", **intervals(change)))
    save(folder, "pathwise", wins)
    save(folder, "components", comp)
    save(folder, "contrasts", main)
    save(folder, "paired", cross)
    save(folder, "sensitivity", check)
    for row in main+cross:
        if row["metric"] in ("r","J","log_r_RR_high_minus_low","dR"):
            print(row["lr"], row.get("pool",""), row["metric"],
                  *(round(row[v], 7) for v in ("value","low","high")))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--seed", type=int, default=1001)
    report(Path(__file__).resolve().parent / "out" / f"pool_val_{arg.parse_args().seed}")
