"""Post-hoc repeatability of the two predeclared scalar gains, standard library only."""
import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path


ARMS = ("W", "R")
SEEDS = tuple(range(7201, 7209))
FIELDS = ("backend", "arm", "metric", "n", "mean", "wins", "se_suffix", "se_readout",
          "se_group", "var_suffix", "var_readout", "var_interaction", "var_group",
          "component_first", "component_suffix", "component_readout",
          "save_suffix", "save_readout", "save_both", "save_group",
          "read_1", "read_2", "read_flips", "suffix_1", "suffix_2", "suffix_flips",
          "loo_read_larger", "loo_suffix_larger")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def mean(xs):
    xs = tuple(xs)
    return math.fsum(xs)/len(xs)


def coordinates(delta, new, old):
    """Four orthogonal contrasts of paired gains, with suffix before readout."""
    require(len(delta) == 4 and all(type(x) in (float, int) and math.isfinite(x)
                                    for x in (*delta, new, old)), "invalid gain inputs")
    a, b, c, d = delta
    factor = new-old
    m = factor*(mean(delta)-(new+old)/2)
    u = factor*mean((a, b, -c, -d))
    v = factor*mean((a, -b, c, -d))
    w = factor*mean((a, -b, -c, d))
    # Same gain from two crossed residual products.
    def risk(p):
        return ((a-p)*(d-p)+(b-p)*(c-p))/4
    scale = max(abs(x) for x in (*delta, new, old))**2
    require(abs(m-(risk(old)-risk(new))) <= 128*math.ulp(scale), "risk cross-check")
    return m, u, v, w


def estimate(pairs):
    """One pair of (mean, suffix, readout, interaction) rows per fixed test start."""
    n = len(pairs)
    require(n and all(len(pair) == 2 for pair in pairs), "expected two groups per start")
    values = [mean((a[0], b[0])) for a, b in pairs]
    squares = [[a[j]**2+b[j]**2 for a, b in pairs] for j in (1, 2, 3)]
    u2, v2, w2 = [math.fsum(xs)/(2*n)**2 for xs in squares]
    total = math.fsum((a[0]-b[0])**2 for a, b in pairs)/(2*n)**2
    out = dict(n=n, mean=mean(values), wins=sum(x > 0 for x in values),
               se_suffix=math.sqrt(u2), se_readout=math.sqrt(v2), se_group=math.sqrt(total),
               var_suffix=u2, var_readout=v2, var_interaction=w2, var_group=total,
               component_first=total-u2-v2+w2, component_suffix=u2-w2,
               component_readout=v2-w2, save_suffix=u2/2, save_readout=v2/2,
               save_both=(u2+v2)/2-w2/4, save_group=total/2)
    for label, j in (("suffix", 1), ("read", 2)):
        halves = [(x+mean((a[j], b[j])), x-mean((a[j], b[j])))
                  for x, (a, b) in zip(values, pairs, strict=True)]
        out[label+"_1"] = mean(x for x, _ in halves)
        out[label+"_2"] = mean(y for _, y in halves)
        out[label+"_flips"] = sum((x < 0 < y) or (y < 0 < x) for x, y in halves)
    if n > 1:
        # The divisor cancels when comparing leave-one-start-out variances.
        differences = [math.fsum(squares[1][:i]+squares[1][i+1:]) -
                       math.fsum(squares[0][:i]+squares[0][i+1:]) for i in range(n)]
        out["loo_read_larger"] = sum(x > 0 for x in differences)
        out["loo_suffix_larger"] = sum(x < 0 for x in differences)
    return out


def load(directory, partial):
    rows = {}
    devices, models = set(), set()
    for arm, seed in product(ARMS, SEEDS):
        path = directory/f"memory-{arm}-{seed}.json"
        if not path.is_file() and partial:
            continue
        job = json.loads(path.read_bytes())
        require((job["arm"], job["seed"], job["split"]) == (arm, seed, "test")
                and not job.get("smoke", False), ("test record", path.name))
        devices.add(job["backend"])
        models.add(job.get("model_hash"))
        groups = job["groups"]
        require([g["i"] for g in groups] == [0, 1], ("group index", path.name))
        for g in groups:
            p = g["pred"]
            require(isinstance(p, dict) and p.get("zero") == 0, ("prediction", path.name))
            if "losses" in g:
                require([x-y for x, y in g["losses"]["48"]] == g["delta"]["48"],
                        ("loss contrasts", path.name))
        rows[arm, seed] = groups
    require(len(devices) <= 1 and devices <= {"cpu", "cuda"}, "mixed or unknown backend")
    require(len(models) <= 1, "mixed frozen models")
    return next(iter(devices), directory.name), rows


def render(backend, count, rows, partial):
    status = "部分核对" if partial else "完整盲测面板"
    doc = ["# 读出与后续训练分别造成多大波动", "",
           f"{backend}，{status}，收到 {count}/16 份盲测记录。"
           "这项诊断在查看结果后追加，不改变预先指定的判据。"
           "只看第 48 步，每个起点先平均两组。G 为 Z 相对 X 的交叉风险降低，H 为 Z 相对零预测的降低。",
           ""]
    if not rows:
        return "\n".join(doc+["暂无可核对的盲测记录。", ""])
    doc.extend(["## 固定起点的重复误差", "",
                "下表的均值和标准误以 10⁻⁶ (nats/图)² 计。"
                "仅换后续时保持首批和读出固定，仅换读出时保持首批和后续固定。"
                "整组重抽还更换首批。各项平方根来自不同的方差估计，有限样本时次序可能倒置。", "",
                "|组别|量|起点数|均值|仅换后续|仅换读出|整组重抽|剔一后读出较大次数|",
                "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        k = r.get("loo_read_larger")
        loo = f"{k}/{r['n']}" if k is not None else "—"
        doc.append(f"|{r['arm']}|{r['metric']}|{r['n']}|{r['mean']*1e6:+.4f}|"
                   f"{r['se_suffix']*1e6:.4f}|{r['se_readout']*1e6:.4f}|"
                   f"{r['se_group']*1e6:.4f}|{loo}|")
    doc.extend(["", "## 每组只保留一份读出", "",
                "两列分别保留第 1 份或第 2 份读出，均保留两条后续。"
                "单位同上。反号按起点计，零值不计为反号。两列共用首批与后续，不能充当独立复验。", "",
                "|组别|量|仅第 1 份|仅第 2 份|起点反号|", "|---|---|---:|---:|---:|"])
    for r in rows:
        doc.append(f"|{r['arm']}|{r['metric']}|{r['read_1']*1e6:+.4f}|"
                   f"{r['read_2']*1e6:+.4f}|{r['read_flips']}/{r['n']}|")
    doc.extend(["", "单独把读出数或后续数从两次增加到四次，预期减少的方差各为相应标准误平方的一半。"
                "两者共享交互项。首批、后续、读出全部重抽的整组次数翻倍，理论上使固定起点的重复方差减半。"
                "各方案成本不同，不能仅按表中大小选择最优配置。"
                "详见[估计与限制](../PRECISION.md)和[原始单位表](precision.csv)。", ""])
    return "\n".join(doc)


def analyze(directory, out, partial=False):
    backend, jobs = load(Path(directory), partial)
    rows = []
    for arm, metric in product(ARMS, ("G", "H")):
        old = "X" if metric == "G" else "zero"
        pairs = [[coordinates(g["delta"]["48"], g["pred"]["Z"], g["pred"][old])
                  for g in groups] for (a, _), groups in jobs.items() if a == arm]
        if pairs:
            rows.append(dict(backend=backend, arm=arm, metric=metric, **estimate(pairs)))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"precision.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".15g") if type(v) is float else v
                             for k, v in row.items()})
    (out/"precision.md").write_text(render(backend, len(jobs), rows, partial),
                                    encoding="utf8", newline="\n")
    return rows


def tests():
    # For c=1 and offset=0 the gains equal the four contrasts.
    toy = []
    for b, s1, s2, d1, d2 in product((-1, 1), repeat=5):
        delta = [2*b+3*s+5*d+7*s*d for s, d in product((s1, s2), (d1, d2))]
        g = coordinates(delta, .5, -.5)
        swapped = coordinates([delta[i] for i in (0, 2, 1, 3)], .5, -.5)
        require(swapped == (g[0], g[2], g[1], g[3]), "row/column swap")
        toy.append(g)
    values = [estimate([(a, b)]) for a, b in product(toy, repeat=2)]
    expected = dict(component_first=2, component_suffix=9/4, component_readout=25/4,
                    var_interaction=49/8, var_group=16.625, save_group=8.3125,
                    save_both=9/8+25/8+3*49/32)
    for k, value in expected.items():
        require(mean(x[k] for x in values) == value, ("finite population", k))
    require(any(x["component_first"] < 0 for x in values), "retain negative estimates")
    null = coordinates([1, 2, 3, 4], 1., 1.)
    require(null == (0., 0., 0., 0.), "identical predictions")
    pair = [coordinates([3, -1, 3, -1], .5, -.5)]*2
    r = estimate([pair, pair])
    require(r["read_flips"] == 2 and r["suffix_flips"] == 0
            and r["var_readout"] == 1. and r["var_suffix"] == 0., "readout split")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    if args.test:
        tests()
        print("Conditional variance and split checks passed.")
    if args.data and args.out:
        print(len(analyze(args.data, args.out, args.partial)), "precision rows")
    elif args.data or args.out or not args.test:
        p.error("supply both --data and --out, or --test")
