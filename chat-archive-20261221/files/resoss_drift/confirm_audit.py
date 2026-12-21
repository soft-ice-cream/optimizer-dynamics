"""NumPy-only check of the six-seed confirmation, independent of report tables.

Run python -B -W error resoss_drift/confirm_audit.py [--partial].
Only a complete six-seed check writes out/confirm_audit.csv. Source and replay
checks cannot establish the identity of past GPU calls from predictions alone.
"""
import argparse
import ast
import csv
import json
from pathlib import Path
import zipfile

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE / "out" / "confirm"
SEEDS = tuple(range(1002, 1008))
POOLS = (1, 2, 16)
P, H, K, M, B = 4, 3, 16, 30, 64
TOL = 2.e-13


def verify_setup():
    assert (ROOT/"protocol.md").read_bytes() == (BASE/"confirm_plan.md").read_bytes()
    meta = json.loads((ROOT/"config.json").read_text(encoding="utf-8"))
    assert tuple(meta["seeds"]) == SEEDS and (meta["pairs"], meta["histories"]) == (P,H)
    assert (meta["K"], meta["m"], meta["beta"]) == (K,M,.9)
    assert meta["A"] == dict(lr=.0001, initial_velocity=0, pools=list(POOLS))
    assert meta["B"] == dict(lr=.001, history_epochs=24, shared_suffix=True)
    assert meta["checks"]["pre_sum_max"] < 1.e-12
    assert max(meta["checks"]["velocity_errors"]) < 1.e-5
    # Static sentinels. Do not import training modules or instantiate torch.
    def compact(text):
        return "".join(ast.unparse(ast.parse(text)).split())
    def source(filename, *checks):
        s = compact((BASE/filename).read_text(encoding="utf-8"))
        for check in checks:
            assert compact(check) in s, (filename, check)
    source("pool_resnet.py", "POOLS=(1,2,K)", "rng=np.random.default_rng([388025,key,path])",
           "pooled=rr[ids].reshape(K,M,B)")
    source("confirm.py",
           "self.begin(state,zero=not history)",
           "if zero:\n    torch._foreach_zero_(self.vel)",
           "torch._foreach_copy_(self.master+self.vel,list(state))",
           "torch._foreach_add_(self.acc,self.master)\ntorch._foreach_mul_(self.vel,.9)",
           "torch._foreach_zero_(self.acc)\nself.train(steps,lr)\nbars.append(flat(self.acc)/M)",
           "w=6*(j+1)*(K-j)/(K*(K+1)*(K+2))", "vecs=[y.mean(0),w@y]",
           "ids=batches(seed,j)\nlp=np.stack([eng.path(root,ids[p],.0001,val) for p in POOLS])",
           "eng.begin(root)\neng.train(base.plan(37100000+seed*100+h,24,'rr'),.001)",
           "ids=base.plan(42100000+seed*100+j,K,'rr').view(K,M,B)\n"
           "lp=np.stack([eng.path(s,ids,.001,val,history=True) for s in histories])")
    with np.load(ROOT/"labels.npz") as f:
        labels = f["y"]
        np.testing.assert_array_equal(np.bincount(labels), np.full(10,200))
    return labels


def verify_orders(seed, j):
    # Independent CPU replay of A with batch row IDs, including pool boundaries.
    rng = np.random.default_rng([388025, seed, j])
    rr = np.stack([rng.permutation(B*M) for _ in range(K)]).reshape(-1,B)
    for p in POOLS:
        ids = np.arange(K*M).reshape(-1,p*M)
        if p > 1:
            ids = rng.permuted(ids, axis=1)
        batches = rr[ids]
        np.testing.assert_array_equal(batches.reshape(-1,B)[ids.ravel().argsort()], rr)
        np.testing.assert_array_equal(np.sort(batches.reshape(K//p,-1),axis=1),
                                      np.broadcast_to(np.repeat(np.arange(B*M),p),(K//p,p*B*M)))


def check_state(path):
    # Check the saved master and velocity tensor payloads without unpickling.
    with zipfile.ZipFile(path) as f:
        assert f.testzip() is None
        raw = [i for i in f.infolist() if "/data/" in i.filename]
        raw.sort(key=lambda i:int(i.filename.split("/")[-1]))
        assert len(raw)%2 == 0 and f.read(raw[0].filename.split("/")[0]+"/byteorder") == b"little"
        halves = np.split(np.array([i.file_size for i in raw]),2)
        np.testing.assert_array_equal(halves[0], halves[1]*2)
        assert sum(halves[0]) == 701466*8
        first = len(raw)//2
        for i in range(2):
            parts = raw[i*first:(i+1)*first]
            a = np.frombuffer(b"".join(f.read(v) for v in parts),dtype=("<f8","<f4")[i])
            assert np.isfinite(a).all() and np.any(a != 0)


def load_part(path, seed, j, labels, windows):
    with np.load(path) as d:
        assert d["seed"].item() == seed and d["index"].item() == j
        assert np.isfinite(d["seconds"].item()) and d["seconds"].item() > 0
        x = d["logp"]
        assert x.shape == (3,windows,len(labels),10) and x.dtype == np.float64
        assert np.isfinite(x).all()
        np.testing.assert_allclose(np.exp(x).sum(-1),1,atol=TOL,rtol=0)
        return x[:,:2,np.arange(len(labels)),labels]


def gaps(logp):
    # Axis 0 enumerates paths. Compute log(arithmetic mean) - mean(log)
    # for each example before reduction. Recenter to retain tiny Jensen gaps.
    center = logp.mean(0)
    d = logp - center
    stable = np.log1p(np.expm1(d).mean(0)) - d.mean(0)
    direct = np.log(np.exp(logp).mean(0)) - center
    error = float(np.max(np.abs(stable-direct)))
    assert error < TOL and stable.min() >= -TOL
    return stable, error


def components(lp):
    # [future, history, window, validation example]. Remove a complete future
    # column at once in the leave-one check because the histories share it.
    local, e1 = gaps(lp)
    group, e2 = gaps(np.log(np.exp(lp).mean(0)))
    total, e3 = gaps(lp.reshape(-1,*lp.shape[2:]))
    residual = float(np.max(np.abs(total-local.mean(0)-group)))
    assert residual < TOL
    return np.stack((local.mean((0,2)), group.mean(1), total.mean(1))), max(e1,e2,e3,residual)


def ratio(pair):
    return pair[1]/pair[0] if min(pair) > TOL else np.nan


def audit(seed, labels):
    folder = ROOT/str(seed)
    row = dict(seed=seed)
    errors = [0.]
    for file in ("root.pt", *(f"history{i}.pt" for i in range(H))):
        if (folder/file).exists():
            check_state(folder/file)
    for part, windows in (("A",2),("B",5)):
        records = []
        for j in range(P):
            file = folder/f"{part}{j}.npz"
            if file.exists():
                assert (folder/"root.pt").exists()
                if part=="A":
                    verify_orders(seed,j)
                else:
                    assert all((folder/f"history{i}.pt").exists() for i in range(H))
                records.append(load_part(file,seed,j,labels,windows))
        row[f"n{part}"] = len(records)
        if len(records) != P:
            continue
        lp = np.stack(records)
        if part=="A":
            a, err = gaps(lp)
            errors.append(err)
            for pool, pair in zip(POOLS,a.mean(-1)):
                row[f"G_A{pool}_U"], row[f"G_A{pool}_W"] = pair
                row[f"r{pool}"] = ratio(pair)
            row["J"] = np.log(row["r1"]/row["r16"])
            ratios = [row[f"r{p}"] for p in POOLS]
            row["A_direction"] = (min(ratios)>1 and row["J"]<0) if np.isfinite(ratios).all() else None
        else:
            raw, err = components(lp)
            errors.append(err)
            loo = [components(np.delete(lp,j,axis=0)) for j in range(P)]
            errors.extend(e for _,e in loo)
            jack = P*raw - (P-1)*np.mean([g for g,_ in loo],axis=0)
            for suffix, values in (("",raw), ("_jack",jack)):
                for name, pair in zip(("within","between","all"),values):
                    for index, window in enumerate(("U","W")):
                        row[f"G_{name}_{window}{suffix}"] = pair[index]
                    row[f"r_{name}{suffix}"] = ratio(pair)
                within, between = row["r_within"+suffix], row["r_between"+suffix]
                row["B_direction"+suffix] = (within>1>between) if np.isfinite([within,between]).all() else None
    row["max_abs_error"] = max(errors)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true",help="Inspect available files without writing.")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions to run this audit.")
    labels = verify_setup()
    rows = [audit(seed,labels) for seed in SEEDS]
    for r in rows:
        print(r["seed"], "A,B", r["nA"],r["nB"], "  ".join(
            f"{k}={r[k]:.9g}" for k in ("r1","r2","r16","J","r_within","r_between","max_abs_error") if k in r))
    if args.partial:
        return
    assert all(a["nA"] == a["nB"] == P for a in rows), "Incomplete results. Use --partial to inspect."
    with (ROOT.parent/"confirm_audit.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
