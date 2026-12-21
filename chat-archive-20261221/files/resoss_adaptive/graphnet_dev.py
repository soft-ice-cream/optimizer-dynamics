"""Development only. All architecture selection and comparison seeds are disjoint."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import csv
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from scipy.stats import rankdata
from node_physics import simulate
import graphnet

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def metrics(labels, score):
    if not (labels.shape == score.shape and np.isfinite(score).all()):
        raise ValueError("Expected finite upper-triangular edge predictions")
    pos = labels.ravel().astype(bool)
    npos = pos.sum()
    nneg = len(pos) - npos
    ranks = rankdata(score.ravel())
    auc = (ranks[pos].sum() - npos * (npos + 1) / 2.) / (npos * nneg)
    return dict(auc=auc, acc=((score > 0.) == labels).mean(),
                bce=np.logaddexp(0., score * (1. - 2.*labels)).mean())


def write(name, rows):
    with (OUT / ("graphnet_" + name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        tab = csv.DictWriter(f, fieldnames=list(rows[0]))
        tab.writeheader()
        tab.writerows(rows)


def evaluate(train, test, seed, tag, variant, repeats, configs, rows, name):
    y, a = train
    v, b = test
    y, v = (np.sign(y), np.sign(v)) if variant == "sign" else (y, v)
    for rep in range(repeats):
        for label, kw in configs.items():
            begin = perf_counter()
            net = graphnet.fit(y, a, seed + 10*rep, **kw)
            trained = perf_counter()
            pred = graphnet.predict(v, net)
            elapsed = perf_counter() - trained
            row = dict(case=tag, observation=variant, model=label, train_n=y.shape[1],
                       dev_n=v.shape[1], train=len(y), dev=len(v), repeat=rep,
                       seed=seed + 10*rep, params=net["num_parameters"],
                       train_seconds=trained-begin, predict_seconds=elapsed, **metrics(b, pred))
            rows.append(row)
            write(name, rows)
            print(tag, variant, rep, label, *(round(float(row[k]), 5)
                  for k in ("auc", "acc", "bce", "train_seconds")), flush=True)


CONFIGS = {
    "vector": dict(kind="vector"),
    "nri": dict(kind="nri"),
    "linear": dict(kind="linear", steps=250, lr=.025),
    "vector_wide": dict(kind="vector", steps=400, width=24, lr=.003, drop=.25),
    "nri_wide": dict(kind="nri", steps=400, width=32, lr=.003, drop=.25),
}


def pilots(star=False):
    rows = []
    for j, (n, lam, variant) in enumerate([
            (5, 1., "raw"), (5, .5, "raw"), (5, 1., "sign"), (10, 1., "raw"),
            (10, .5, "raw"), (10, 1., "sign")]):
        s = 1230100000 + 20000*j
        train = simulate(6144//n, n, s, eps=.06, lam=lam)
        dev = simulate(1280, n, s+5000, eps=.06, lam=lam)
        config = {"star": dict(kind="star")} if star else CONFIGS
        evaluate(train, dev, s+10000, f"n{n}_lam{lam}", variant, 1, config, rows,
                 "selection_star" if star else "selection")


def compare(repeats=3):
    """Fresh development streams after architecture choice. No early stopping."""
    rows = []
    for rep in range(repeats):
        seed = 1231000000 + rep * 1000000
        cases = ((5, 1.), (10, 1.), (5, .5), (10, .5))
        samples = {}
        for k, (n, lam) in enumerate(cases):
            ds = seed + 100000*k + 20000
            samples[n, lam] = (ds, *simulate(1536, n, ds, eps=.06, lam=lam))
        for k, (n, lam) in enumerate(cases):
            s = seed + 100000*k
            budget = 6144//n
            total = budget * (8 if lam == 1. else 1)
            y, a = simulate(total, n, s, eps=.06, lam=lam)
            plans = [("vector_wide", graphnet.VECTOR, 1, False),
                     ("fixed", None, 0, False)]
            if lam == 1.:
                plans += [("nri_wide", graphnet.NRI, 1, False),
                          ("linear", CONFIGS["linear"], 1, False),
                          ("vector_wide", graphnet.VECTOR, 1, True),
                          ("fixed", None, 0, True),
                          ("vector_wide", graphnet.VECTOR, 8, False)]
            for name, cfg, mult, signed in plans:
                size = budget * mult
                begin = perf_counter()
                if cfg is None:
                    model = {}
                else:
                    model = graphnet.fit(y[:size], a[:size], s+40000, signed=signed, **cfg)
                elapsed = perf_counter() - begin
                if rep == 0 and cfg is not None:
                    suffix = "sign" if signed else "raw"
                    path = OUT / f"graphnet_dev_{name}_{suffix}_{n}_{lam}_{mult}.npz"
                    np.savez_compressed(path, **model)
                tasks = [(n, lam)]
                if name == "vector_wide" and mult == 1:
                    tasks.append((15-n, lam))
                    if lam == 1. and not signed:
                        tasks.append((n, .5))
                for test_n, test_lam in tasks:
                    ds, v, e = samples[test_n, test_lam]
                    start = perf_counter()
                    pred = (graphnet.predict(v, model) if model
                            else graphnet.reference(v, signed=signed))
                    sec = perf_counter() - start
                    row = dict(repeat=rep, observation="sign" if signed else "raw",
                               model=name, train_n=n, train_lambda=lam, multiple=mult,
                               dev_n=test_n, dev_lambda=test_lam, train_graphs=size,
                               train_nodes=size*n, train_labels=size*n*(n-1)//2,
                               dev_graphs=len(e), train_seed=s if model else 0, dev_seed=ds,
                               fit_seed=s+40000 if model else 0, params=model.get("num_parameters",0),
                               train_seconds=elapsed if model else 0., predict_seconds=sec,
                               **metrics(e, pred))
                    rows.append(row)
                    write("dev", rows)
                    print(rep, row["observation"], name, mult, n, lam, test_n, test_lam,
                          *(round(float(row[k]), 5) for k in ("auc", "acc", "bce")), flush=True)


def longer(mult=8):
    """Post-selection sensitivity. Same graphs and held-out development samples."""
    rows = []
    for rep in range(3):
        for k, n in enumerate((5, 10)):
            s = 1231000000 + rep * 1000000 + 100000*k
            size = mult * (6144 // n)
            # Generate the same pool before slicing. The final partial
            # simulator batch can otherwise draw different nuisance values.
            y, a = simulate(8 * (6144 // n), n, s, eps=.06, lam=1.)
            y, a = y[:size], a[:size]
            v, e = simulate(1536, n, s+20000, eps=.06, lam=1.)
            cfg = dict(graphnet.VECTOR, steps=1600)
            start = perf_counter()
            model = graphnet.fit(y, a, s+40000, **cfg)
            elapsed = perf_counter() - start
            pred = graphnet.predict(v, model)
            indices = np.random.default_rng(s+40000).integers(size, size=(1600, 48))
            row = dict(repeat=rep, n=n, steps=1600, train_graphs=size,
                       graphs_seen=len(np.unique(indices)), train_seed=s, fit_seed=s+40000,
                       dev_seed=s+20000, train_seconds=elapsed, **metrics(e, pred))
            rows.append(row)
            tag = "longer" if mult == 8 else "longer_base"
            write(tag, rows)
            if rep == 0:
                np.savez_compressed(OUT / f"graphnet_dev_{tag}_{n}.npz", **model)
            print(row, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["pilots"]:
        pilots()
    elif sys.argv[1:] == ["star"]:
        pilots(True)
    elif sys.argv[1:] == ["compare"]:
        compare()
    elif sys.argv[1:] == ["longer"]:
        longer()
    elif sys.argv[1:] == ["longer_base"]:
        longer(1)
    else:
        raise SystemExit("Expected pilots, star, compare, longer or longer_base")
