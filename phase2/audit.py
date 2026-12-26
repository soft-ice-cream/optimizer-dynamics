"""Recompute tables from unrounded outputs of the two short GitHub Actions runs."""
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CELLS = ("WW", "WP", "PW", "PP")
HORIZONS = (1, 4, 8, 16)


def ratio(vals):
    a, b, c, d = vals
    assert min(vals) > 0
    return a*d/(b*c)


def generalized(grams, cutoff):
    # Generalized spectrum in the numerically identifiable output range.
    a, b = (grams[k] for k in "WP")
    z, u = np.linalg.eigh((a+b+(a+b).T)/2)
    assert z[0] >= -1e-12*z[-1]
    keep = z > cutoff*z[-1]
    v = u[:, keep] / np.sqrt(z[keep])
    vals = np.linalg.eigvalsh(v.T @ b @ v)
    assert vals[0] > 0 and vals[-1] < 1
    r = vals/(1-vals)
    return int(keep.sum()), r[0], r[-1], r[-1]/r[0]


def direction(data):
    seed = data["seed"]
    cells = data["cells"]
    grams = {k: np.array(v) for k, v in data["gram"].items()}
    assert math.isclose(data["h"]**2, math.prod(data["radii"].values()), rel_tol=1e-13)
    assert set(cells) == set(CELLS)
    for r, g in grams.items():
        assert g.shape == (16, 16) and np.allclose(g, g.T, rtol=1e-11, atol=1e-16)
        assert np.linalg.eigvalsh(g)[0] > -1e-10*np.trace(g)
        for i, d in enumerate("WP"):
            assert math.isclose(g.diagonal()[8*i:8*i+8].mean(), cells[r+d]["T"], rel_tol=1e-12)
    C, F = [ratio([cells[k][stat] for k in CELLS]) for stat in ("T", "finite")]
    rank, low, high, spread = generalized(grams, 1e-8)
    rank2, _, _, spread2 = generalized(grams, 1e-10)
    heads = dict(seed=seed, h=data["h"], W=data["radii"]["W"], P=data["radii"]["P"],
                 **{k: cells[k]["T"] for k in CELLS}, C=C, finite_C=F,
                 sep_error=max(C, 1/C)**0.25, rank=rank, low=low, high=high, spread=spread,
                 rank_tight=rank2, spread_tight=spread2)
    table = []
    for k in CELLS:
        cell = cells[k]
        assert len(cell["rows"]) == 8
        def column(key):
            return np.array([v[key] for v in cell["rows"]])
        a, b, p, m, coin, selected, oracle, drift, kl = map(
            column, ("slope_A", "slope_B", "positive", "negative", "random",
                     "selected", "oracle", "drift", "kl"))
        c, o = (p+m)/2, (p-m)/2
        improvement = np.sign(a)*o
        bound = abs(b)-2*abs(a-b)-abs(o-b)
        assert np.all(improvement >= bound-1e-12)
        err = max(abs(c-drift-kl))
        assert max(err, max(abs(c-coin)), max(abs(c-selected-improvement)),
                   max(abs(c-oracle-abs(o)))) < 2e-12 and min(kl) >= -1e-13
        # Triangle inequalities and total variance for symmetric pairs.
        s = cell["finite"]/cell["T"]
        lo = abs(1-cell["odd_error"])**2
        hi = (1+cell["odd_error"])**2+cell["even_ratio"]**2
        assert lo-1e-11 <= s <= hi+1e-11
        table.append(dict(seed=seed, cell=k, T=cell["T"], finite=cell["finite"], finite_over_T=s,
                          odd_error=cell["odd_error"], even_ratio=cell["even_ratio"],
                          coin=c.mean(), chosen=selected.mean(), oracle=oracle.mean(),
                          drift=drift.mean(), kl=kl.mean(), residual=err,
                          sign_gain=improvement.mean(), ceiling=abs(o).mean(),
                          efficiency=improvement.sum()/abs(o).sum(), aligned=int((improvement>0).sum()),
                          better_than_zero=int((selected<0).sum()), both_worse=int((oracle>0).sum()),
                          sign_agreement=int((a*b>0).sum()), slope_B_correct=int((b*o>0).sum()),
                          abs_ab=abs(a-b).mean(), abs_ob=abs(o-b).mean()))
    return heads, table


def gate(data):
    assert data["check"] < 1e-11
    out = []
    for arm in ("WWW", "PPP"):
        for h in HORIZONS:
            st = data["results"][arm][str(h)]
            assert st["full_rms"] > 0
            for typ in ("external", "fixed"):
                for proj in ("", "_specific"):
                    stat = st[typ+proj]
                    c, b = stat["cosine"], math.sqrt(stat["power_ratio"])
                    assert abs(c) <= 1+1e-12
                    assert abs(stat["relative"]**2-(1+b*b-2*c*b)) < 1e-10
                    assert abs(stat["shape"]**2-(1-max(0,c)**2)) < 1e-10
                    assert abs(stat["scale"]*b-max(0,c)) < 1e-10
                    if h == 1:
                        assert stat == st["fixed"+proj]
                    out.append(dict(seed=data["seed"], arm=arm[0], step=h, model=typ,
                                    projection="specific" if proj else "class", **stat))
    return out


def read(name, seed):
    data = json.loads((ROOT/f"{name}-{seed}.json").read_text(encoding="utf-8"))
    assert data["seed"] == seed
    return data


def save(name, rows):
    for row in rows:
        assert all(isinstance(v, str) or math.isfinite(v) for v in row.values())
    def output(row):
        return {k: (format(x, ".10g") if isinstance(x, (float, np.floating)) else x)
                for k, x in row.items()}
    with (ROOT/f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(output(r) for r in rows)


def main():
    heads, cells, propagation = [], [], []
    for seed in (6401, 6402, 6403):
        head, table = direction(read("rays", seed))
        heads.append(head)
        cells.extend(table)
        print(seed, "C", head["C"], "finite C", head["finite_C"], "span", head["spread"])
    for seed in (6501, 6502, 6503):
        rows = gate(read("gate", seed))
        propagation.extend(rows)
        for r in rows:
            if r["step"] == 16 and r["projection"] == "specific":
                print(seed, r["arm"], r["model"], "rel", r["relative"],
                      "shape", r["shape"], "power", r["power_ratio"])
    assert len(cells) == 12 and len(propagation) == 96
    print("Equal cell means over 96 paired directions")
    for k in ("coin", "chosen", "oracle", "drift", "kl", "sign_gain", "ceiling"):
        print(k, np.mean([r[k] for r in cells]))
    for k in ("aligned", "better_than_zero", "both_worse", "sign_agreement", "slope_B_correct"):
        print(k, sum(r[k] for r in cells))
    save("directions", heads)
    save("decomposition", cells)
    save("propagation", propagation)


if __name__ == "__main__":
    main()
