"""Compare completed CPU and CUDA runs without pooling their seed counts.

python -Bm phase3.replicate --cpu phase3/cpu --cuda phase3/cuda --out phase3/results/hardware.csv

diff_k = CE48(k) - CE48(full) on B, bias_k = CPU diff_k - CUDA diff_k, in nats.
Cosines use corresponding block labels after each run's own projection. They do
not compare raw parameter vectors. A blank cosine denotes a degenerate projection.
"""
import argparse
from pathlib import Path

from phase3.audit import METHODS, TOL, audit, dot, norm, reject, require, unit
from phase3.report import PANEL, PRIMARY, dump, load_panel


def directions(job):
    basis = []
    for k in ("a", "t", "w"):
        v = reject(unit(job[k]), basis)
        if norm(v) > TOL:
            basis.append(unit(v))
    result = {}
    for k, b in dict(job["b"], oracle=job["oracle"]).items():
        p = reject(b, basis)
        result[k] = unit(p) if norm(p) > 1e-12*max(1e-20, norm(b)) else None
    return result


def read(directory, backend):
    jobs, sources = load_panel(directory, partial=True)
    records = {}
    for job, src in zip(jobs, sources, strict=True):
        key = job["arm"], job["seed"]
        require(src["backend"] == backend, f"{key}: expected {backend}")
        for field in ("init", "order"):
            h = job[field]
            require(len(h) == 64 and all(c in "0123456789abcdef" for c in h),
                    f"{key}: malformed {field} hash")
        # Recheck every completed run, even if the other platform is still pending.
        diag = audit(job)
        sec = job["seconds"]
        stats = dict(sha256=src["sha256"], torch=job["torch"], init=job["init"], order=job["order"],
                     alpha=job["alpha"], r=diag["r"], geom=diag["geom"], replay=job["max_replay"],
                     time_batches=job["time_batches"], sec_full=sec["full"], sec_time=sec["time"],
                     time_ratio=sec["time"]/sec["full"], budget_ok=int(sec["time"] <= sec["full"]),
                     ce_base=job["eval"]["base"]["ce"], ce_full=job["eval"]["full"]["ce"])
        for k in PRIMARY + ("external", "minus"):
            stats["diff_"+k] = job["eval"][k]["ce"]-stats["ce_full"]
        records[key] = stats, directions(job)
    return records


def compare(key, cpu, cuda):
    (c, u), (g, v) = cpu, cuda
    row = dict(arm=key[0], seed=key[1], init_match=int(c["init"] == g["init"]),
               order_match=int(c["order"] == g["order"]), alpha_match=int(c["alpha"] == g["alpha"]),
               batches_match=int(c["time_batches"] == g["time_batches"]))
    row["paired"] = row["init_match"] * row["order_match"]
    for k in c:
        row["cpu_"+k], row["cuda_"+k] = c[k], g[k]
        if k.startswith("diff_"):
            name = k[5:]
            row["bias_"+name] = c[k]-g[k]
            row["same_sign_"+name] = int((c[k]>0) == (g[k]>0) and (c[k]<0) == (g[k]<0))
    for k in (*METHODS, "oracle"):
        row["cos_"+k] = max(-1., min(1., dot(u[k], v[k]))) if u[k] and v[k] else None
    return row


def process(cpu, cuda, out):
    require(out.suffix.lower() == ".csv", "output must be a CSV")
    c, g = read(cpu, "cpu"), read(cuda, "cuda")
    rows = [compare(key, c[key], g[key]) for key in PANEL if key in c and key in g]
    require(rows, "no common completed CPU and CUDA jobs")
    out.parent.mkdir(parents=True, exist_ok=True)
    dump(out, rows)
    pairs = [r for r in rows if r["paired"]]
    print(f"Completed CPU {len(c)}, CUDA {len(g)}, common {len(rows)}, matching hashes {len(pairs)}")
    for r in rows:
        if not r["paired"]:
            print(r["arm"], r["seed"], "hash mismatch, excluded from paired summary")
    if pairs:
        print("Equal angles", sum(r["alpha_match"] for r in pairs),
              "equal static batch counts", sum(r["batches_match"] for r in pairs),
              "over budget CPU/CUDA", *(sum(1-r[k+"_budget_ok"] for r in pairs) for k in ("cpu","cuda")))
        for k in ("base", "pool", "time", "external"):
            worst = max(abs(r["bias_"+k]) for r in pairs)
            signs = sum(r["same_sign_"+k] for r in pairs)
            print(f"{k}: max absolute difference {worst:.6g} nats, same sign {signs}/{len(pairs)}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("--cpu", "--cuda", "--out"):
        p.add_argument(flag, type=Path, required=True)
    process(**vars(p.parse_args()))
