"""Replay the phase 5 sampling and verify the frozen forecasts without training.

--records-only uses just the standard library. Both --native choices construct
the model on the CPU. The choice specifies the source runtime for its rounding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from . import predict as ridge

ROOT = Path(__file__).resolve().parent
STATE = tuple(range(7301, 7309))
SEEDS = ridge.FIT_SEEDS + ridge.TEST_SEEDS + STATE
DEVICES = ("cpu", "cuda")
NPARAM = 5_362_762
GRID = 22
LOCK_KEYS = ("features", "pred", "first", "states")


def require(condition, why):
    if not condition:
        raise ValueError(why)


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def valid_hash(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def check_hashes(values, n, label):
    require(isinstance(values, list) and len(values) == n and all(map(valid_hash, values)), label)


def check_matrix(rows, n, m, name):
    require(len(rows) == n and all(len(row) == m for row in rows), name)
    for row in rows:
        for x in row:
            ridge.finite(x)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def read(path):
    data = path.read_bytes()
    record = json.loads(data, object_pairs_hook=unique_object)
    json.dumps(record, allow_nan=False)
    return record, hash_bytes(data)


def check_streams(record):
    for k in ("first", "suffix", "read"):
        require(len(record[k]) == 2, k)
        for marks in record[k]:
            check_hashes(marks, 2, k)
    require(len(record["states"]) == 2, "two step-34 states")
    for state in record["states"]:
        check_hashes(state, 3, "step-34 parameter and moment hashes")


def check_main(job, bundle, model_hash):
    arm, seed = job["arm"], job["seed"]
    fit = seed in ridge.FIT_SEEDS
    require(job["split"] == ("fit" if fit else "test"), "wrong split")
    if fit:
        require("model_hash" not in job, "unexpected model in calibration record")
    else:
        require(bundle is not None, "test record without the frozen model file")
        require(job["model_hash"] == model_hash, "wrong frozen model hash")
    groups = job["groups"]
    require([g["i"] for g in groups] == [0, 1], "group indices")
    locked = [[g[k] for k in LOCK_KEYS] for g in groups]
    raw = json.dumps(locked, sort_keys=True, allow_nan=False).encode()
    require(hash_bytes(raw) == job["lock"], "step-34 lock")
    for g in groups:
        check_streams(g)
        a, b = map(ridge.check_features, g["inputs"])
        f = ridge.check_features(g["features"])
        require(f == {k: a[k]-b[k] for k in f}, "signed step-34 feature differences")
        if fit:
            require(g["pred"] is None, "non-null calibration forecast")
        else:
            p = ridge.predict(bundle, arm, seed, f)
            require(set(g["pred"]) == set(p), "forecast fields")
            for k, value in p.items():
                require(math.isclose(value, ridge.finite(g["pred"][k]), abs_tol=2e-14, rel_tol=1e-10),
                        f"forecast {k} in group {g['i']}")
        for t in ("34", "38", "48"):
            cells = g["losses"][t]
            check_matrix(g["function"][t], 2, 5, f"two function probes at {t}")
            diffs = [ridge.finite(x)-ridge.finite(y) for x, y in cells]
            require(len(cells) == 4 and diffs == g["delta"][t], f"loss differences at {t}")
            if t == "34":
                require(cells[:2] == cells[2:], "step-34 losses already depend on suffix")


def check_state(job):
    # state.py records the draws directly, with no fitted model or main-study lock.
    check_streams(job)
    times = {"35", "38", "48"}
    require(set(job["free_hash"]) == set(job["parts"]) == times, "state times")
    require(set(job["forecast"]) == times | {"34"}, "probe times")
    check_matrix(list(job["forecast"].values()), 4, 4, "four probe losses per time")
    check_hashes(job["motion_hash"], 4, "four displacement control states")
    check_matrix([job["motion"]], 1, 4, "four displacement probe losses")
    for t in times:
        check_hashes(job["free_hash"][t], 4, "four free states")
        cell = job["parts"][t]
        check_matrix(cell["ce"], 4, 4, f"four loss cells at {t}")
        require(len(cell["gram"]) == 2, f"two readouts at {t}")
        size = 12 if t == "48" else 10
        for gram in cell["gram"]:
            check_matrix(gram, size, size, f"{size} contrasts at {t}")
    a, b, c, d = job["forecast"]["34"]
    require(a == b and c == d, "step-34 output depends on the moments")


def collect(folder, platform, state=False):
    """Snapshot the list of eligible jobs once, including partially populated panels."""
    prefix = "state" if state else "memory"
    seeds = STATE if state else ridge.FIT_SEEDS + ridge.TEST_SEEDS
    expected = {f"{prefix}-{a}-{s}.json": (a, s) for a in ridge.ARMS for s in seeds}
    jobs = {}
    for path in sorted(folder.glob(f"{prefix}-*.json")):
        require(path.name in expected, f"unexpected record {path}")
        arm, seed = expected[path.name]
        job, digest = read(path)
        require((job["arm"], job["seed"], job["backend"]) == (arm, seed, platform), path)
        require(type(job["seed"]) is int and job["smoke"] is False and job["n"] == NPARAM, path)
        require(0 <= job["locked_seconds"] <= job["total"], f"timing in {path}")
        require(valid_hash(job["init"]) and valid_hash(job["order"]), path)
        check_hashes(job["pools"], 4, path)
        check_hashes(job["probe"], 2, path)
        check_hashes(job["state"], 3, path)
        jobs[arm, seed] = (job, digest)
    return jobs


def sampling_fields(job, state):
    streams = [job] if state else job["groups"]
    return [job[k] for k in ("order", "pools", "probe")] + [
        {k: g[k] for k in ("first", "suffix", "read")} for g in streams]


def records(root=ROOT):
    """Check source digests, the joint lock of both groups and every forecast."""
    root = Path(root)
    require(root.is_dir(), f"missing archive directory {root}")
    panels, counts = {}, {}
    by_seed, starts = {}, {}
    for label in (*DEVICES, "state"):
        state = label == "state"
        platform = "cpu" if state else label
        jobs = collect(root/label, platform, state)
        panels[label] = jobs
        bundle = model_hash = None
        model_file = root/f"model-{platform}.json"
        if not state and model_file.is_file():
            bundle, model_hash = read(model_file)
            ridge._check_model(bundle)
            require(bundle["backend"] == platform, model_file)
        fit = test = sources = 0
        for (arm, seed), (job, digest) in jobs.items():
            name = f"{label}/{arm}-{seed}"
            try:
                if state:
                    check_state(job)
                else:
                    check_main(job, bundle, model_hash)
                    if seed in ridge.FIT_SEEDS:
                        fit += 1
                        if bundle is not None:
                            require(bundle["sources"][f"memory-{arm}-{seed}.json"] == digest,
                                    "calibration source hash")
                            sources += 1
                    else:
                        test += 1
                marks = sampling_fields(job, state)
                require(by_seed.setdefault(seed, marks) == marks, "arms or platforms use different data")
                require(starts.setdefault((platform, seed), job["init"]) == job["init"],
                        "initialization differs across optimizers")
            except (ValueError, KeyError, TypeError) as err:
                raise ValueError(f"{name} failed: {err}") from err
        if state:
            counts[label] = dict(files=len(jobs), free_hashes=12*len(jobs),
                                 motion_hashes=4*len(jobs), gram_matrices=6*len(jobs))
        else:
            refit = sources == 16
            if refit:
                require(ridge.fit_model(root/label) == bundle, f"{label} changed calibration coefficients")
            counts[label] = dict(fit=fit, test=test, locks=fit+test, model=bool(bundle),
                                 sources=sources, refit=refit, model_hashes=test, forecasts=14*test)
    return panels, counts


def keys(seed):
    """Initial model, prefix, index seeds and augmentation seeds within one start."""
    base = 30_000_000 + 100*seed
    draws = [base+90]
    for i in range(1 if seed in STATE else 2):
        draws.extend(base+10*i+k for k in range(6))
    return [seed, 10_000+seed] + draws + [k+100_000_000 for k in draws]


def redraw(seed):
    """Generate index and augmentation end-state hashes, without any image tensors."""
    import torch

    def generator(k):
        return torch.Generator(device="cpu").manual_seed(k)

    def sha(x):
        return hash_bytes(x.contiguous().numpy().tobytes())

    def draw(pool, batches, key):
        take = torch.randperm(len(pool), generator=generator(key))[:200*batches]
        ids = pool[take]
        require(len(torch.unique(ids)) == 200*batches, f"duplicate within a draw at {key}")
        rng = generator(key+100_000_000)
        for _ in range(batches):
            torch.randint(9, (2, 200), generator=rng)
            torch.rand(200, 1, 1, 1, generator=rng)
        return [sha(ids), sha(rng.get_state())]

    order = torch.randperm(45_000, generator=generator(10_000+seed))
    require(torch.equal(order.sort().values, torch.arange(45_000)), "bad permutation")
    # Fixed, disjoint slices of a verified permutation. Redraws reuse their own slice.
    b, s, x, d = order[6600:12600], order[12600:33000], order[33000:35000], order[35000:]
    base = 30_000_000 + seed*100
    fields = [sha(order), [sha(p) for p in (b, s, x, d)], draw(x, 3, base+90)]
    for i in range(1 if seed in STATE else 2):
        offset = base+10*i
        fields.append(dict(first=[draw(b, 1, offset+j) for j in (0, 1)],
                           suffix=[draw(s, 14, offset+j) for j in (2, 3)],
                           read=[draw(d, 3, offset+j) for j in (4, 5)]))
    return fields


def initialize(seed, ref=None):
    """Fingerprint the native start and both rounding rules from the same uniforms."""
    import numpy as np
    import torch
    import train
    from phase3.initial import bins, digest
    from phase3.rounding import two_roundings

    torch.manual_seed(seed)
    flat = torch.cat([p.detach().flatten() for p in train.ViT().parameters()]).numpy()
    once, twice, tokens = two_roundings(seed)
    require(len(flat) == NPARAM and len(tokens) == 12672, "unexpected ViT size")
    require(np.array_equal(flat[:len(tokens)], tokens), "token initialization")
    rest = flat[len(tokens):]
    require(np.array_equal(rest, once) or np.array_equal(rest, twice), "unknown uniform rounding")
    require(np.max(np.abs(once.astype(np.float64)-twice)) <= 2.**-26, "uniform bound")
    shifts = None if ref is None else ref["offsets"]
    offsets, mark = bins(tokens, GRID, shifts)
    require(len(offsets) == 396 and all(type(x) is int and 0 <= x < 32 for x in offsets),
            "bad token offsets")
    info = dict(init=digest(flat), offsets=offsets, token_bin=mark, uniform_once=digest(once),
                uniform_twice=digest(twice), rounding="once" if np.array_equal(rest, once) else "twice")
    if ref is not None:
        for k in ("token_bin", "uniform_once", "uniform_twice"):
            require(info[k] == ref[k], f"initialization at {seed} disagrees on {k}")
    return info


def replay(panels, native, root=ROOT, write_reference=False):
    import torch
    require(native in DEVICES, "unknown runtime")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    all_keys = [k for seed in SEEDS for k in keys(seed)]
    require(len(set(all_keys)) == len(all_keys), "colliding seed assignments")
    path = Path(root)/"cuda-starts.json"
    if write_reference:
        require(native == "cuda" and not path.exists(), "need a fresh CUDA reference path")
        reference = {}
    else:
        reference = read(path)[0]
        require(set(reference) == {str(s) for s in SEEDS}, "initialization reference panel")
    draws = exact = compared = 0
    for seed in SEEDS:
        ref = reference.get(str(seed))
        local = initialize(seed, ref)
        if write_reference:
            ref = reference[str(seed)] = local
        require(valid_hash(ref["init"]), "initialization reference hash")
        require(ref["rounding"] in ("once", "twice"), "bad reference rounding rule")
        if native == "cuda":
            require(ref == local, f"changed CUDA runtime initialization at {seed}")
        elif ref["rounding"] != local["rounding"]:
            compared += 1
        expected = redraw(seed)
        for label, jobs in panels.items():
            state = label == "state"
            platform = "cpu" if state else label
            for arm in ridge.ARMS:
                if (arm, seed) not in jobs:
                    continue
                job = jobs[arm, seed][0]
                tag = f"{label} {arm} {seed}"
                require(expected == sampling_fields(job, state), f"draw hashes differ at {tag}")
                draws += 7 if state else 13
                if platform == native or platform == "cuda":
                    source = local if platform == native else ref
                    require(job["init"] == source["init"], f"initial hash differs at {tag}")
                    exact += 1
    if write_reference:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(reference, sort_keys=True, separators=(",", ":"))+"\n")
    return dict(native=native, seeds=len(SEEDS), distinct_keys=len(all_keys),
                files=sum(map(len, panels.values())), draw_pairs=draws,
                exact_start_files=exact, seeds_different_rounding=compared if native == "cpu" else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native", choices=DEVICES)
    mode.add_argument("--records-only", action="store_true")
    p.add_argument("--write-reference", action="store_true")
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    if args.write_reference and args.native != "cuda":
        p.error("--write-reference needs --native cuda")
    panels, counts = records(args.root)
    print(json.dumps(counts, sort_keys=True))
    if args.native:
        result = replay(panels, args.native, args.root, args.write_reference)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
