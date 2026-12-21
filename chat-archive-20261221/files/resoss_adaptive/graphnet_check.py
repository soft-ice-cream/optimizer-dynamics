"""Input symmetry, model serialization, star factors, and development summary."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import io
import csv
import json
from pathlib import Path
import sys
import numpy as np
import graphnet
from node_physics import simulate

ROOT = Path(__file__).resolve().parent / "results"


def _star_exact(rng):
    # Only the central factor couples adjacent edges. The other node
    # factors are unary, so two rounds are sufficient for exact marginals.
    n = 4
    i, j = np.triu_indices(n, 1)
    v = rng.normal(size=(n, n))
    g = np.zeros((n, n, n))
    g[0, 1:, 1:] = rng.normal(size=(n-1, n-1))
    g = (g + g.transpose(0, 2, 1)) * .5
    bits = ((np.arange(1 << len(i))[:, None] >> np.arange(len(i))) & 1)
    A = np.zeros((len(bits), n, n))
    A[:, i, j] = A[:, j, i] = bits
    logp = (A*v).sum((1, 2)) - .5*np.einsum("bij,ijk,bik->b", A, g, A)
    p = np.exp(logp - logp.max())
    exact = np.log((p @ bits) / (p @ (1.-bits)))
    tensor = graphnet.torch.as_tensor
    # Damped updates converge geometrically on this acyclic factorization.
    pred = graphnet.star_logits(tensor(v[None]).float(), tensor(g[None]).float(),
                                rounds=16)[0, i, j].numpy()
    return np.max(np.abs(pred-exact))


def check():
    seed = 1239100000
    rng = np.random.default_rng(seed)
    y, labels = simulate(64, 5, seed, .06, 1.)
    v, _ = simulate(91, 5, seed+1000, .06, 1.)
    large, _ = simulate(20, 10, seed+2000, .06, .5)
    idx = rng.permutation(5)
    i, j = np.triu_indices(5, 1)
    out = dict(seed=seed, exact_small_star_error=_star_exact(rng), models=[])
    assert out["exact_small_star_error"] < 1.e-5
    for kind, signed in (("vector", False), ("nri", False), ("star", False),
                         ("linear", False), ("vector", True)):
        kwargs = dict(seed=seed+3000, kind=kind, steps=7, bs=13, signed=signed)
        original = y.copy()
        model = graphnet.fit(y, labels, **kwargs)
        again = graphnet.fit(y, labels, **kwargs)
        assert np.array_equal(y, original)
        score = graphnet.predict(v, model)
        assert np.array_equal(score, graphnet.predict(v, again))
        handle = io.BytesIO()
        np.savez_compressed(handle, **model)
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as restored:
            assert np.array_equal(score, graphnet.predict(v, restored))
        assert graphnet.predict(large, model).shape == (20, 45)
        A = np.zeros((len(v), 5, 5))
        A[:, i, j] = A[:, j, i] = score
        perm = graphnet.predict(v[:, idx], model)
        errs = dict(permutation=np.max(np.abs(A[:, idx[i], idx[j]]-perm)),
                    global_sign=np.max(np.abs(graphnet.predict(-v, model)-score)),
                    batch=np.max(np.abs(graphnet.predict(v, model, batch=17)-score)))
        if signed:
            errs["sign_only"] = np.max(np.abs(graphnet.predict(np.sign(v), model)-score))
        assert max(errs.values()) < 3.e-5, errs
        out["models"].append(dict(kind=kind, signed=signed, errors=errs))
    data = json.dumps(out, indent=2, default=float)
    (ROOT / "graphnet_check.json").write_text(data + "\n", encoding="utf-8")
    print(data)


def summary():
    with (ROOT / "graphnet_dev.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = ("observation", "model", "train_n", "train_lambda",
            "multiple", "dev_n", "dev_lambda")
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    result = []
    for key, parts in groups.items():
        assert sorted(int(r["repeat"]) for r in parts) == [0, 1, 2]
        out = dict(zip(keys, key))
        for col in ("auc", "acc", "bce", "train_seconds", "predict_seconds"):
            values = np.array([float(r[col]) for r in parts])
            out[col] = values.mean()
            out[col+"_sd"] = values.std(ddof=1)
        out["training_graphs_used"] = 0.
        if key[1] != "fixed":
            used = []
            for r in parts:
                steps = 250 if r["model"] == "linear" else 400
                rr = np.random.default_rng(int(r["fit_seed"]))
                used.append(len(np.unique(rr.integers(int(r["train_graphs"]), size=(steps,48)))))
            out["training_graphs_used"] = float(np.mean(used))
        result.append(out)
        print(*key, *(f"{out[c]:.5f}" for c in ("auc", "acc", "bce")))
    assert len(result) == 26
    with (ROOT / "graphnet_summary.csv").open("w", newline="", encoding="utf-8") as f:
        tab = csv.DictWriter(f, fieldnames=list(result[0]))
        tab.writeheader()
        tab.writerows(result)


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        check()
    elif sys.argv[1:] == ["summary"]:
        summary()
    else:
        raise SystemExit("Expected verify or summary")
