"""Audit saved block coordinates without Torch. Run python -Bm phase3.audit FILE... > audit.csv."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys


METHODS = ("full", "external", "end", "now", "pool", "time", "random")
PAIRS = {"full": "minus", "pool": "poolminus"}
TOL = 1e-10


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def dot(x, y):
    return math.fsum(u*v for u, v in zip(x, y, strict=True))


def norm(x):
    return math.hypot(*x)


def add(x, y, factor):
    return [u + factor*v for u, v in zip(x, y, strict=True)]


def unit(x):
    n = norm(x)
    return [v/n for v in x] if n else [0.]*len(x)


def reject(v, basis):
    # Reorthogonalized modified Gram-Schmidt in the small block space.
    for _ in range(2):
        for q in basis:
            v = add(v, q, -dot(v, q))
    return v


def ratio(error, scale):
    return abs(error)/scale if scale else (0. if error == 0 else math.inf)


def feasible_angle(w, perp, directions):
    # Reconstruct the first feasible common angle, including the untested negatives.
    if not directions or norm(perp) <= 1e-12*norm(w):
        return 0.
    largest = [max(map(abs, group)) for group in zip(*directions, strict=True)]
    alpha = .1
    while alpha >= 1e-7:
        center = add(w, perp, math.cos(alpha)-1)
        if min(add(center, largest, -norm(perp)*math.sin(alpha))) >= 0:
            return alpha
        alpha *= .5
    return 0.


def audit(d):
    """Return numeric diagnostics. Positive T and gain favor the chosen sign.

    pred_B estimates the odd term T, excluding the common shift of the pair.
    actual_dist and actual_offset are normalized by the original total step.
    The serialized FP32 residuals can be bounded here but are not raw parameters.
    """
    w, a, t, oracle = (d[k] for k in ("w", "a", "t", "oracle"))
    b, x, ev = d["b"], d["x"], d["eval"]
    c2, alpha = d["c2"], d["alpha"]
    require(set(b) == set(METHODS), "incomplete or unknown directions")
    require(set(x) == set(ev) == {"base", *METHODS, *PAIRS.values()}, "branch mismatch")
    for v in (w, a, t, oracle, *b.values(), *x.values()):
        require(0 < len(v) == len(w) and all(map(math.isfinite, v)), "invalid block vector")
    require(min(w) > 0 and math.isfinite(c2) and c2 >= 0, "invalid step lengths")
    require(dot(t, t) <= c2*(1+TOL), "decay projection longer than decay")
    require(0 <= alpha <= .1+1e-14, "invalid common angle")
    Q = []
    for v in (a, t):
        q = reject(unit(v), Q)
        if norm(q) > TOL:
            Q.append(unit(q))
    perp = reject(w, Q)
    if norm(perp) > TOL*norm(w):
        Q.append(unit(perp))
    center = add(w, perp, math.cos(alpha)-1)
    r = norm(perp)*math.sin(alpha)
    distance = 2*norm(perp)*math.sin(alpha/2)
    step = math.sqrt(math.fsum((c2, dot(w, w), 2*dot(t, w))))
    require(step > 0, "zero total step")
    P = {k: reject(v, Q) for k, v in dict(b, B=oracle).items()}
    dirs = {k: unit(P[k]) for k in METHODS if norm(P[k]) > 1e-12*max(1e-20, norm(b[k]))}
    require(alpha == feasible_angle(w, perp, list(dirs.values())), "common angle mismatch")
    if "norms" in d:
        for k in METHODS:
            require(abs(norm(P[k])-d["norms"][k]) <= TOL*norm(b[k]), f"{k}: projection norm")
    out = dict(r=r, best_B=r*norm(P["B"]), best_full=r*norm(P["full"]),
               geom_norm=0., geom_weight=0., geom_slope=0., geom_decay=0.,
               geom_dist=0., geom_x=0., actual_norm=0., actual_slope=0., actual_dist=0.,
               actual_offset=0.)

    def check(k, expected, target_dist):
        u, e = x[k], ev[k]
        require(min(u) >= -TOL*norm(w), f"{k}: negative coefficient")
        for field in ("norm", "slope", "dist", "ce", "ce33", "acc"):
            require(math.isfinite(e[field]) and e[field] >= 0, f"{k}: invalid {field}")
        require(e["acc"] <= 1 and max(e["norm"], e["slope"]) < 1e-4, f"{k}: FP32 bound")
        if "parts" in e:
            parts = e["parts"]
            require(len(parts) == 5 and min(parts) >= 0 and
                    abs(math.fsum(parts)/len(parts)-e["ce"]) < 1e-13, f"{k}: B batch average")
        dx = add(u, w, -1)
        length = math.sqrt(math.fsum((c2, dot(u, u), 2*dot(t, u))))
        errors = dict(geom_norm=ratio(length-step, step),
                      geom_weight=ratio(norm(u)-norm(w), norm(w)),
                      geom_slope=ratio(dot(a, dx), norm(a)*step),
                      geom_decay=ratio(dot(t, dx), norm(t)*norm(w)),
                      geom_dist=ratio(norm(dx)-target_dist, norm(w)),
                      geom_x=ratio(norm(add(u, expected, -1)), norm(w)))
        for key, err in errors.items():
            require(err <= TOL, f"{k}: {key}={err:g}")
            out[key] = max(out[key], err)
        out["actual_norm"] = max(out["actual_norm"], e["norm"])
        out["actual_slope"] = max(out["actual_slope"], e["slope"])
        observed = ratio(e["dist"]-norm(dx), step)
        out["actual_dist"] = max(out["actual_dist"], observed)
        if "offset_err" in e:
            err = e["offset_err"]
            require(math.isfinite(err) and err >= 0 and
                    max(e["norm"], e["slope"], observed) <= err+TOL,
                    f"{k}: inconsistent rounding error")
            out["actual_offset"] = max(out["actual_offset"], err)

    check("base", w, 0.)
    base = ev["base"]["ce"]
    for k in METHODS:
        # The descent direction is minus this normalized projected cost gradient.
        u = dirs.get(k, [0.]*len(w))
        active = bool(r and norm(u))
        check(k, add(center, u, -r) if active else w, distance if active else 0.)
        for name, v in (("B", oracle), ("full", b["full"])):
            cos = dot(u, unit(P[name]))
            out[f"cos_{name}_{k}"] = cos
            out[f"pred_{name}_{k}"] = r*dot(u, v)
            require(abs(out[f"pred_{name}_{k}"]-cos*out[f"best_{name}"])
                    <= TOL*norm(w)*norm(v), f"{k}: {name} projection mismatch")
        out[f"virtual_gap_{k}"] = out["best_full"]-out[f"pred_full_{k}"]
        gain = out[f"gain_{k}"] = base-ev[k]["ce"]
        if k in PAIRS:
            m = PAIRS[k]
            check(m, add(center, u, r) if active else w, distance if active else 0.)
            independent = dot(oracle, add(x[m], x[k], -1))/2
            require(abs(independent-out[f"pred_B_{k}"]) <= TOL*norm(w)*norm(oracle),
                    f"{k}: B derivative does not match stored displacements")
            T = out[f"T_{k}"] = (ev[m]["ce"]-ev[k]["ce"])/2
            C = out[f"C_{k}"] = (ev[m]["ce"]+ev[k]["ce"])/2-base
            require(math.isclose(T-C, gain, rel_tol=1e-12, abs_tol=1e-13), f"{k}: T-C")
            # This compares a finite intervention with a derivative, not an identity.
            out[f"error_B_{k}"] = T-out[f"pred_B_{k}"]
    if "cross" in d:
        for path in ("VA", "VB", "RA", "RB"):
            cell = d["cross"][path]
            ref, plus, minus = (cell[k] for k in ("base", "full", "minus"))
            require(min(ref, plus, minus) >= 0, f"{path}: invalid cross loss")
            if path == "RB":
                require(all(cell[k] == ev[k]["ce"] for k in ("base", "full", "minus")),
                        "RB cell differs from the primary endpoint")
            out[f"T_{path}"] = (minus-plus)/2
            out[f"C_{path}"] = (minus+plus)/2-ref
        out["error_A_full"] = out["T_VA"]-out["pred_full_full"]
    out["geom"] = max(v for key, v in out.items() if key.startswith("geom_"))
    require(all(map(math.isfinite, out.values())), "nonfinite diagnostics")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    rows = []
    for path in parser.parse_args().files:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
        rows.append(dict(seed=d["seed"], arm=d["arm"], **audit(d)))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
