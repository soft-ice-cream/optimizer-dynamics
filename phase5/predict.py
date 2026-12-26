"""Frozen ridge forecasts for phase 5, with no numerical or training dependencies.

Fit on 7101--7108 only. At step 34, call predict(bundle, arm, seed, features)
before creating future batches or terminal probes. See PREDICT.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ARMS = ("W", "R")
FIT_SEEDS = tuple(range(7101, 7109))
TEST_SEEDS = tuple(range(7201, 7209))
COMMON = ("ce", "entropy", "decay")
EXTRA = {"Z": "free", "grad": "grad", "move": "move", "brier": "brier"}
FEATURES = COMMON + tuple(EXTRA.values())
METHODS = ("zero", "raw", "X", *EXTRA)
PENALTY = 0.25
RANK_TOL = 1.e-8
SCHEMA = "phase5-ridge-1"
COMPARISONS = (("Z", "X"), ("Z", "grad"), ("Z", "move"), ("Z", "brier"),
               ("Z", "zero"), ("Z", "raw"), ("X", "zero"), ("X", "raw"),
               ("grad", "X"), ("move", "X"), ("brier", "X"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(x):
    require(type(x) in (float, int) and math.isfinite(x), "expected a finite number")
    return float(x)


def mean(seq):
    seq = tuple(seq)
    return math.fsum(seq) / len(seq)


def dot(x, y):
    return math.fsum(u*v for u, v in zip(x, y, strict=True))


def rms(v):
    return math.sqrt(dot(v, v) / len(v))


def standardized(x, scale):
    # A training column with identically zero input stays disabled at test time.
    return x / scale if scale else 0.


def check_features(features):
    require(isinstance(features, dict) and set(features) == set(FEATURES),
            f"expected just the seven step-34 differences {FEATURES}")
    return {k: finite(features[k]) for k in FEATURES}


def _solve_spd(matrix, rhs):
    """Cholesky solve for the small positive-definite ridge system."""
    n = len(rhs)
    lower = [[0.]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            a = matrix[i][j] - dot(lower[i][:j], lower[j][:j])
            if i == j:
                require(a > 0., "invalid ridge matrix")
                lower[i][j] = math.sqrt(a)
            else:
                lower[i][j] = a/lower[j][j]
    x = [0.]*n
    for i in range(n):
        x[i] = (rhs[i] - dot(lower[i][:i], x[:i])) / lower[i][i]
    for i in reversed(range(n)):
        rest = math.fsum(lower[j][i]*x[j] for j in range(i+1, n))
        x[i] = (x[i] - rest) / lower[i][i]
    return x


def _remove(column, basis):
    """Modified Gram--Schmidt, twice. Keep loadings for future rows."""
    v, load = list(column), [0.]*len(COMMON)
    for _ in range(2):
        for q, weights in basis:
            w = dot(q, v)/len(v)
            v = [x-w*y for x, y in zip(v, q, strict=True)]
            load = [x+w*y for x, y in zip(load, weights, strict=True)]
    return v, load


def _fit_arm(rows):
    """Exactly two pairs per calibration start, so every row has equal weight."""
    n = len(rows)
    require(n == 2*len(FIT_SEEDS), "need two pairs at each calibration start")
    features = [check_features(f) for f, _ in rows]
    y = [finite(v) for _, v in rows]
    raw = {k: [f[k] for f in features] for k in FEATURES}
    scale = {k: rms(raw[k]) for k in FEATURES}
    z = {k: [standardized(v, scale[k]) for v in raw[k]] for k in FEATURES}
    cols = [z[k] for k in COMMON]
    xrows = list(zip(*cols, strict=True))
    gram = [[dot(u, v)/n + (PENALTY if i == j else 0.)
             for j, v in enumerate(cols)] for i, u in enumerate(cols)]
    base = _solve_spd(gram, [dot(v, y)/n for v in cols])
    residual_y = [v-dot(x, base) for v, x in zip(y, xrows, strict=True)]

    basis = []
    for i, col in enumerate(cols):
        r, load = _remove(col, basis)
        length = rms(r)
        if length > RANK_TOL:
            load[i] -= 1.
            basis.append(([v/length for v in r], [-v/length for v in load]))

    heads = {}
    for name, k in EXTRA.items():
        _, load = _remove(z[k], basis)
        # Evaluate the same expression that will be used on a new row.
        v = [u-dot(x, load) for u, x in zip(z[k], xrows, strict=True)]
        length = rms(v)
        active = length > RANK_TOL
        coeff = 0.
        if active:
            u = [a/length for a in v]
            coeff = dot(u, residual_y)/(n*(1+PENALTY))
        heads[name] = dict(projection=load, residual_rms=length, active=active, coef=coeff)
    return dict(scale=scale, base=base, rank=len(basis), heads=heads)


def _apply(model, features):
    f = check_features(features)
    z = {k: standardized(f[k], model["scale"][k]) for k in FEATURES}
    x = [z[k] for k in COMMON]
    base = dot(x, model["base"])
    out = {"zero": 0., "raw": f["ce"], "X": base}
    for name, k in EXTRA.items():
        head = model["heads"][name]
        out[name] = base
        if head["active"]:
            v = (z[k]-dot(x, head["projection"])) / head["residual_rms"]
            out[name] += head["coef"]*v
    return {k: finite(v) for k, v in out.items()}


def _protocol():
    return dict(schema=SCHEMA, fit_seeds=list(FIT_SEEDS), test_seeds=list(TEST_SEEDS),
                groups=[0, 1], target_step=48, common=list(COMMON), extra=EXTRA.copy(),
                penalty=PENALTY, rank_tol=RANK_TOL)


def _check_model(bundle):
    require(bundle["protocol"] == _protocol(), "different forecast protocol")
    require(set(bundle["arms"]) == set(ARMS), "missing or unknown optimizer")
    require(bundle["backend"] in ("cpu", "cuda"), "unknown fitting backend")
    names = {f"memory-{a}-{s}.json" for a in ARMS for s in FIT_SEEDS}
    require(set(bundle["sources"]) == names, "unexpected calibration panel")
    for digest in bundle["sources"].values():
        require(len(digest) == 64 and all(x in "0123456789abcdef" for x in digest),
                "bad calibration digest")
    for m in bundle["arms"].values():
        require(set(m["scale"]) == set(FEATURES) and all(finite(x) >= 0 for x in m["scale"].values()),
                "bad scales")
        require(0 <= m["rank"] <= len(COMMON) and set(m["heads"]) == set(EXTRA), "bad heads")
        for v in [m["base"], *(h["projection"] for h in m["heads"].values())]:
            require(len(v) == len(COMMON), "bad projection or coefficient size")
            for x in v:
                finite(x)
        for h in m["heads"].values():
            s = finite(h["residual_rms"])
            require(s >= 0 and h["active"] is (s > RANK_TOL), "bad rank decision")
            require(finite(h["coef"]) == 0 or h["active"], "disabled nonzero correction")
    return bundle


def load_model(path):
    return _check_model(json.loads(Path(path).read_bytes()))


def predict(bundle, arm, seed, features):
    """The runtime interface consumes one feature record, never a group or target."""
    require(arm in ARMS and type(seed) is int and seed in TEST_SEEDS, "not a test start")
    require(bundle["protocol"] == _protocol(), "different forecast protocol")
    return _apply(bundle["arms"][arm], features)


def _read_panel(dirs, split, partial=False):
    if isinstance(dirs, (str, Path)):
        dirs = [dirs]
    roots = list(dict.fromkeys(Path(d).resolve() for d in dirs))
    require(roots and all(p.is_dir() for p in roots), "missing input directory")
    # Build the permitted file names first. Calibration never opens a test record.
    seeds = FIT_SEEDS if split == "fit" else TEST_SEEDS
    records, hashes, devices = {}, {}, set()
    for arm in ARMS:
        for seed in seeds:
            name = f"memory-{arm}-{seed}.json"
            paths = [root/name for root in roots if (root/name).is_file()]
            if not paths and partial:
                continue
            require(len(paths) == 1, f"expected one copy of {name}, found {len(paths)}")
            content = paths[0].read_bytes()
            job = json.loads(content)
            require((job["arm"], job["seed"], job["split"]) == (arm, seed, split),
                    f"wrong file identity {name}")
            require(job.get("smoke", False) is False, f"smoke record {name}")
            groups = job["groups"]
            require([g["i"] for g in groups] == [0, 1], f"wrong group indices {name}")
            for g in groups:
                check_features(g["features"])
                require(len(g["delta"]["48"]) == 4, f"expected four terminal cells {name}")
                for x in g["delta"]["48"]:
                    finite(x)
                if split == "fit":
                    require(g.get("pred") is None, "calibration cannot contain test predictions")
            devices.add(job["backend"])
            hashes[name] = hashlib.sha256(content).hexdigest()
            records[arm, seed] = groups
    require(len(devices) == 1 and devices <= {"cpu", "cuda"}, "empty or mixed-backend panel")
    return records, hashes, devices.pop()


def fit_model(dirs):
    """Read only the sixteen calibration files from one or more directories."""
    jobs, hashes, backend = _read_panel(dirs, "fit")
    arms = {}
    for arm in ARMS:
        rows = [(g["features"], mean(g["delta"]["48"]))
                for s in FIT_SEEDS for g in jobs[arm, s]]
        arms[arm] = _fit_arm(rows)
    return _check_model(dict(protocol=_protocol(), backend=backend, sources=hashes, arms=arms))


def risk(delta, d):
    """Unbiased half-squared error for the conditional mean. May be negative."""
    a, b, c, e = delta
    return ((a-d)*(e-d) + (b-d)*(c-d))/4


def gain(delta, baseline, candidate):
    return (candidate-baseline)*(mean(delta)-(baseline+candidate)/2)


def _score_pair(bundle, arm, seed, g, offline):
    d = predict(bundle, arm, seed, g["features"])
    stored = g.get("pred")
    if stored is None:
        require(offline, f"{arm}{seed} has no recorded prediction")
    else:
        require(set(stored) == set(METHODS), "prediction methods missing")
        for k in METHODS:
            require(math.isclose(finite(stored[k]), d[k], abs_tol=2.e-14, rel_tol=1.e-10),
                    f"recorded prediction disagrees with frozen model at {arm}{seed}/{g['i']}/{k}")
        d = {k: float(stored[k]) for k in METHODS}
    delta = g["delta"]["48"]
    risks = {k: risk(delta, d[k]) for k in METHODS}
    gains = {}
    for new, old in COMPARISONS:
        value = gain(delta, d[old], d[new])
        err = abs(risks[old]-risks[new]-value)
        scale = max([abs(v) for v in delta] + [abs(d[old]), abs(d[new])])**2
        require(err <= 1.e-13*scale+1.e-28, "cross-risk identity failed")
        gains[new+"-"+old] = value
    return dict(arm=arm, seed=seed, i=g["i"], recorded=stored is not None, target=mean(delta),
                pred=d, risk=risks, gain=gains)


def _aggregate(rows):
    return {field: {name: mean(r[field][name] for r in rows) for name in rows[0][field]}
            for field in ("risk", "gain")}


def score_model(bundle, dirs, *, partial=False, offline=False):
    _check_model(bundle)
    jobs, hashes, backend = _read_panel(dirs, "test", partial)
    require(backend == bundle["backend"], "calibration and evaluation backends differ")
    pairs, starts, summary = [], [], {}
    for (arm, seed), groups in jobs.items():
        row = [_score_pair(bundle, arm, seed, g, offline) for g in groups]
        pairs.extend(row)
        starts.append(dict(arm=arm, seed=seed, **_aggregate(row)))
    for arm in ARMS:
        rows = [z for z in starts if z["arm"] == arm]
        if rows:
            agg = _aggregate(rows)
            wins = {k: sum(z["gain"][k] > 0 for z in rows) for k in agg["gain"]}
            summary[arm] = dict(n=len(rows), wins=wins, **agg)
    return dict(fit_backend=bundle["backend"], test_backend=backend, sources=hashes,
                all_recorded=all(z["recorded"] for z in pairs), complete=len(starts) == 16,
                pairs=pairs, starts=starts, summary=summary)


def self_test():
    # Orthogonal sign columns make the ridge answer available in closed form.
    def row(i):
        t = lambda k: 1. if (i & k).bit_count() % 2 == 0 else -1.
        f = dict(ce=2*t(1), entropy=.25*t(2), decay=1.e-6*t(3), free=8*t(1)+4*t(4),
                 grad=t(1), move=t(2)+t(5), brier=0.)
        return f, .75*t(1)-.5*t(2)+.25*t(3)+2*t(4)

    rows = [row(i) for i in range(16)]
    model = _fit_arm(rows)
    require(model["rank"] == 3 and not model["heads"]["grad"]["active"], "rank check failed")
    for i, (f, _) in enumerate(rows):
        d = _apply(model, f)
        inv = _apply(model, {k: -v for k, v in f.items()})
        x = (.75*f["ce"]/2-.5*f["entropy"]/.25+.25*f["decay"]/1.e-6)/(1+PENALTY)
        z = x+(-2 if i & 4 else 2)/(1+PENALTY)
        for k in METHODS:
            require(abs(d[k]+inv[k]) < 1.e-13, "failed to reverse sign")
        for k, target in (("X", x), ("Z", z), ("grad", x), ("move", x), ("brier", x)):
            require(abs(d[k]-target) < 1.e-12, "wrong analytic coefficient")
    cells = [1., -2., 3., -4.]
    require(risk(cells, 0) < 0, "negative cross-risk was lost")
    require(risk(cells, 1.)-risk(cells, 2.) == gain(cells, 1., 2.), "wrong gain")
    degenerate = _fit_arm([(dict.fromkeys(FEATURES, 0.), 1.)]*16)
    raw_only = _apply(degenerate, rows[0][0])
    require(all(raw_only[k] == 0. for k in METHODS if k != "raw"), "inactive column leaked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", type=Path, nargs="+", metavar="DIR")
    mode.add_argument("--score", type=Path, nargs="+", metavar="DIR")
    mode.add_argument("--self-test", "--test", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Step-34 forecast checks passed.")
        return
    if args.fit:
        if not args.out or args.partial or args.offline or args.model:
            parser.error("fit requires --out FILE and a complete calibration panel")
        result = fit_model(args.fit)
    else:
        if not args.model:
            parser.error("score requires --model FILE")
        result = score_model(load_model(args.model), args.score,
                             partial=args.partial, offline=args.offline)
    data = json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if args.out:
        if args.fit and args.out.exists():
            require(args.out.read_bytes() == data.encode("utf8"), "existing frozen model differs")
        else:
            args.out.parent.mkdir(exist_ok=True, parents=True)
            args.out.write_text(data, encoding="utf8", newline="\n")
        print("Fitted" if args.fit else "Scored", args.out)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
