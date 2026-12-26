"""Read-only replay of the phase 5 dense panel, including partial archives.

python -B -m phase5.dense_check --records-only
python -B -m phase5.dense_check --native cpu

The first mode needs the standard library. The second uses the original Linux
CPU runtime for exact initialization fingerprints. No training or images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent/"dense"
SEEDS = range(7401, 7409)
FILES = {f"conditional-{arm}-{seed}.json": (arm, seed) for seed in SEEDS for arm in "WR"}
ROWS = [[0, 34], [0, 35]] + [[i, t] for i in (1, 2) for t in range(36, 49)]
MARKS = ("order", "pools", "first", "common", "remaining", "suffix", "read")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def vector(x, n):
    require(isinstance(x, list) and len(x) == n and
            all(type(v) in (int, float) and math.isfinite(v) for v in x), f"expected {n} finite entries")


def hashes(x, n):
    require(isinstance(x, list) and len(x) == n and
            all(isinstance(v, str) and len(v) == 64 and
                all(c in "0123456789abcdef" for c in v) for v in x), f"expected {n} SHA-256 digests")


def check_psd(g, tol, name):
    """Cholesky test on the symmetric part plus a tolerance on the diagonal."""
    n = len(g)
    lower = [[0.]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            require(abs(g[i][j]-g[j][i]) <= tol, f"{name} asymmetric at {i},{j}")
            a = (g[i][j]+g[j][i])/2 - math.fsum(lower[i][k]*lower[j][k] for k in range(j))
            if i == j:
                require(math.isfinite(a) and a+tol > 0, f"{name} indefinite at pivot {i}")
                lower[i][i] = math.sqrt(a+tol)
            else:
                lower[i][j] = a/lower[j][j]


def geometry(job):
    """Test necessary identities without reconstructing unarchived image logits."""
    require(job["rows"] == ROWS, "wrong suffix or step order")
    n = len(ROWS)
    g, mu, loss, ce = (job[k] for k in ("gram", "mean", "losses", "ce"))
    vector(ce, n)
    for matrix, width in ((g, n), (mu, 10), (loss, 2)):
        require(isinstance(matrix, list) and len(matrix) == n, "expected 28 rows")
        for row in matrix:
            vector(row, width)
    tol = max(1e-24, 1e-10*max(abs(g[i][i]) for i in range(n)))
    for i in range(n):
        a, b = loss[i]
        require(min(a, b) >= 0 and a-b == ce[i], f"CE difference at {ROWS[i]}")
        require(abs(math.fsum(mu[i])) <= 1e-10, f"uncentered logits at {ROWS[i]}")
        # CE is sqrt(2)-Lipschitz in centered scores. G averages over 10 classes.
        require(g[i][i] >= 0 and ce[i]**2 <= 20*(g[i][i]+tol), f"CE bound at {ROWS[i]}")
    bias = [[math.fsum(x*y for x, y in zip(u, v, strict=True))/10 for v in mu] for u in mu]
    residual = [[g[i][j]-bias[i][j] for j in range(n)] for i in range(n)]
    check_psd(g, tol, "full Gram")
    check_psd(bias, tol, "class means")
    check_psd(residual, tol, "image-dependent Gram")


def check_record(job, arm, seed, platform="cpu"):
    require((job["arm"], job["seed"], job["backend"]) == (arm, seed, platform), "wrong identity")
    require(type(job["seed"]) is int and job["smoke"] is False and job["n"] == 5362762,
            "expected the full ViT")
    vector([job["total"]], 1)
    require(job["total"] > 0, "bad duration")
    hashes([job["init"], job["order"], job["remaining"]], 3)
    hashes(job["pools"], 4)
    hashes(job["state"], 3)
    for field, count in (("states", 3), ("states35", 3), ("first", 2), ("suffix", 2)):
        require(len(job[field]) == 2, field)
        for group in job[field]:
            hashes(group, count)
    hashes(job["common"], 2)
    hashes(job["read"], 2)
    geometry(job)


def records(directory=ROOT, platform="cpu"):
    jobs, shared = {}, {}
    for path in sorted(Path(directory).glob("conditional-*.json")):
        require(path.name in FILES, f"unexpected file {path.name}")
        arm, seed = FILES[path.name]
        try:
            job = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
            check_record(job, arm, seed, platform)
            marks = [job[k] for k in ("init", *MARKS)]
            require(shared.setdefault(seed, marks) == marks, "arms disagree on initialization or draws")
        except (KeyError, ValueError, TypeError, ArithmeticError) as err:
            raise ValueError(f"{path.name} failed: {err}") from err
        jobs[arm, seed] = job
    return jobs


def digest(x):
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


def initial(seed):
    import torch
    import train
    torch.manual_seed(seed)
    flat = torch.cat([p.detach().reshape(-1) for p in train.ViT().parameters()])
    require(flat.device.type == "cpu" and flat.numel() == 5362762, "expected a CPU ViT")
    return digest(flat)


def redraw(seed):
    """Independent replay using lists of indices and ordered set subtraction."""
    import torch

    def perm(n, k):
        return torch.randperm(n, generator=torch.Generator(device="cpu").manual_seed(k)).tolist()

    def ids_hash(ids):
        return digest(torch.tensor(ids, dtype=torch.int64))

    def draw(pool, n, k):
        pick = [pool[i] for i in perm(len(pool), k)[:n]]
        require(n % 200 == 0 and len(set(pick)) == n, "non-unique batch indices")
        gen = torch.Generator(device="cpu").manual_seed(k+100_000_000)
        for _ in range(n//200):
            torch.randint(9, (2, 200), generator=gen)
            torch.rand(200, 1, 1, 1, generator=gen)
        return pick, [ids_hash(pick), digest(gen.get_state())]

    order = perm(45000, 10000+seed)
    require(sorted(order) == list(range(45000)), "bad initial permutation")
    first, later = order[6600:12600], order[12600:33000]
    unused, read = order[33000:35000], order[35000:]
    k = 30_000_000 + 100*seed
    common, shared = draw(later, 200, k+2)
    exclude = set(common)
    rest = [v for v in later if v not in exclude]
    require(len(rest) == 20200, "wrong remaining pool")
    tails = [draw(rest, 2600, k+j) for j in (3, 4)]
    for ids, _ in tails:
        require(exclude.isdisjoint(ids), "shared batch reused")
    return dict(order=ids_hash(order), pools=list(map(ids_hash, (first, later, unused, read))),
                first=[draw(first, 200, k+j)[1] for j in (0, 1)], common=shared,
                remaining=ids_hash(rest), suffix=[pair for _, pair in tails],
                read=draw(read, 200, k+5)[1])


def verify(directory=ROOT, native=None, platform="cpu"):
    require(platform in ("cpu","cuda") and native in (None, platform), "unsupported runtime")
    jobs = records(directory, platform)
    starts = sorted({seed for _, seed in jobs})
    files = len(jobs)
    result = dict(files=files, expected=len(FILES), complete=files == len(FILES),
                  missing=[name for name, key in FILES.items() if key not in jobs],
                  arms={a: sum(arm == a for arm, _ in jobs) for a in "WR"},
                  distinct_starts=len(starts), paired_starts=files-len(starts),
                  gram_matrices=files, class_means=28*files, ce_differences=28*files,
                  native=native, exact_start_files=0, draw_pairs=0)
    if native is not None and jobs:
        import torch
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(2)
        for seed in starts:
            replay = redraw(seed)
            replay["init"] = initial(seed)
            for arm in "WR":
                job = jobs.get((arm, seed))
                if job is None:
                    continue
                for key, expected in replay.items():
                    require(job[key] == expected, f"{arm}{seed}: {key} differs from the CPU replay")
                result["exact_start_files"] += 1
                result["draw_pairs"] += 6
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native", choices=["cpu","cuda"])
    parser.add_argument("--platform", choices=["cpu","cuda"], default="cpu")
    mode.add_argument("--records-only", action="store_true")
    parser.add_argument("--data", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.native, args.platform), sort_keys=True))


if __name__ == "__main__":
    main()
