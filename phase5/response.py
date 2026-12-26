"""Exploratory two-time response analysis. See RESPONSE.md for the frozen design.

python -B -m phase5.response --test
python -B -m phase5.response --data phase5/dense --out phase5/dense/results
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ARMS = ("W", "R")
FIT = tuple(range(7401, 7405))
TEST = tuple(range(7405, 7409))
STEPS = tuple(range(36, 49))
PARTS = ("raw", "mean", "shape")
LABELS = dict(raw="原始函数", mean="图像共同平移", shape="去均值形状")
ROWS = [[0, 34], [0, 35]] + [[i, t] for i in (1, 2) for t in STEPS]
PANEL = {(arm, seed) for arm in ARMS for seed in FIT+TEST}
EPS = 1.e-12


def require(ok, info):
    if not ok:
        raise ValueError(info)


def mean(xs):
    xs = tuple(xs)
    return math.fsum(xs)/len(xs)


def vector(x, n):
    return (isinstance(x, list) and len(x) == n
            and all(type(v) in (float, int) and math.isfinite(v) for v in x))


def matrix(x, k):
    return isinstance(x, list) and len(x) == len(ROWS) and all(vector(v, k) for v in x)


def check_gram(g, scale, name):
    """A tiny diagonal shift is used for the PSD check only, never for scoring."""
    tol = max(scale*1.e-10, 1.e-300)
    lower = []
    for i, row in enumerate(g):
        l = []
        for j in range(i):
            require(abs(row[j]-g[j][i]) <= tol, (name, "asymmetry", i, j))
            rest = math.fsum(l[k]*lower[j][k] for k in range(j))
            l.append((row[j]-rest)/lower[j][j])
        d = row[i]+tol-math.fsum(x*x for x in l)
        require(d > 0 and math.isfinite(d), (name, "non-PSD", i))
        lower.append(l+[math.sqrt(d)])


def matrices(job):
    require(job["rows"] == ROWS and not job.get("smoke", False), "row order or smoke input")
    g, m, ce, losses = (job[k] for k in ("gram", "mean", "ce", "losses"))
    require(matrix(g, len(ROWS)) and matrix(m, 10) and matrix(losses, 2)
            and vector(ce, len(ROWS)), "bad array size or nonfinite data")
    for i, (x, d, pair) in enumerate(zip(m, ce, losses, strict=True)):
        require(abs(math.fsum(x)) <= 1.e-10, ("uncentered classes", i))
        require(math.isclose(pair[0]-pair[1], d, rel_tol=1.e-10, abs_tol=1.e-13),
                ("inconsistent CE difference", i))
        require(d*d <= 20*g[i][i]+1.e-12, ("CE exceeds logit bound", i))
    common = [[math.fsum(a*b for a, b in zip(x, y, strict=True))/10
               for y in m] for x in m]
    shape = [[row[j]-common[i][j] for j in range(len(ROWS))] for i, row in enumerate(g)]
    grams = dict(raw=g, mean=common, shape=shape)
    scale = max(abs(row[i]) for i, row in enumerate(g))
    for name, gram in grams.items():
        check_gram(gram, scale, name)
    return grams


def observe(g, t, floor):
    """All dot products refer to one bank. Row 0 is u, row 1 is v."""
    i, j = ROWS.index([1, t]), ROWS.index([2, t])
    uu, vv, uv = g[0][0], g[1][1], g[0][1]
    u1, u2, v1, v2 = g[0][i], g[0][j], g[1][i], g[1][j]
    projection = uv/vv if vv > floor else 0.
    rr = uu-projection*uv if vv > floor else 0.
    if rr > floor:
        r1, r2 = projection*v1-u1, projection*v2-u2
        mr = r1*r2/(2*rr)
    else:
        rr = r1 = r2 = mr = 0.
    A, M = (g[i][i]+g[j][j])/4, g[i][j]/2
    return dict(A=A, M=M, AM=A-M, B_u=uu/2, B_v=vv/2, B_r=rr/2,
                C_u=(u1+u2)/4, C_v=(v1+v2)/4, C_r=(r1+r2)/4,
                M_r=mr, projection=projection, r_active=int(rr > 0), floor=floor)


def decode(job):
    grams = matrices(job)
    g = grams["raw"]
    floor = EPS*max(g[0][0], g[1][1], 0.)
    data = {(part, t): observe(grams[part], t, floor) for part in PARTS for t in STEPS}
    for t in STEPS:
        for key in ("A", "M", "C_u", "C_v"):
            a, b, c = [data[part, t][key] for part in PARTS]
            scale = max(abs(a), abs(b), abs(c), 1.e-300)
            require(abs(a-b-c) <= 1.e-10*scale+1.e-15, ("component mismatch", t, key))
    return data


def fit(records):
    """No fitted statistic uses any input from the later four starts."""
    require(set(records) == set(FIT), "calibration requires exactly seeds 7401..7404")
    coefficients = {}
    for part in PARTS:
        for t in STEPS:
            rows = [records[s][part, t] for s in FIT]
            floor = math.fsum(r["floor"] for r in rows)/2
            values = []
            for x in ("u", "v", "r"):
                B = math.fsum(r["B_"+x] for r in rows)
                C = math.fsum(r["C_"+x] for r in rows)
                values.append(C/B if B > floor else 0.)
            coefficients[part, t] = tuple(values)
    return coefficients


def score(row, coef):
    a, b, c = coef
    d = dict(row, a=a, b=b, c=c)
    for k, x, name in ((a, "u", "au"), (b, "v", "bv"), (c, "r", "cr")):
        d["B_"+name] = k*k*d["B_"+x]
        d["C_"+name] = k*d["C_"+x]
    # r is perpendicular to v by construction, on every evaluation start.
    d["B_bv_cr"] = d["B_bv"]+d["B_cr"]
    d["C_bv_cr"] = d["C_bv"]+d["C_cr"]
    for name in ("au", "bv", "cr", "bv_cr"):
        d["H_"+name] = 2*d["C_"+name]-d["B_"+name]
        d["R_"+name] = d["M"]-d["H_"+name]
    d["gain_35_34"] = d["H_bv"]-d["H_au"]
    d["gain_r"] = d["H_cr"]
    d["gain_both_34"] = d["H_bv_cr"]-d["H_au"]
    d["gap_r"] = d["M_r"]-d["gain_r"]
    scale = max(abs(x) for x in (d["B_bv_cr"], d["C_bv"], d["C_cr"], 1.e-300))
    require(abs(d["H_bv_cr"]-d["H_bv"]-d["gain_r"]) <= 1.e-12*scale,
            "increment mismatch")
    require(all(math.isfinite(v) for v in d.values()), "nonfinite score")
    return d


def process(keys, read, partial):
    """Read all complete calibration panels, freeze coefficients, then open test data."""
    require(keys <= PANEL, ("unexpected panel", keys-PANEL))
    require(partial or keys == PANEL, ("missing starts", sorted(PANEL-keys)))
    active = [a for a in ARMS if all((a, s) in keys for s in FIT)]
    bank, hashes, backends, locked = {}, {}, set(), {}

    def load(arm, seed):
        raw = read(arm, seed)
        job = json.loads(raw)
        require(job["arm"] == arm and type(job["seed"]) is int and job["seed"] == seed,
                ("file identity", arm, seed))
        require(job["backend"] in ("cpu", "cuda"), ("backend", job["backend"]))
        backends.add(job["backend"])
        require(len(backends) == 1, "do not combine devices")
        bank[arm, seed] = decode(job)
        hashes[arm, seed] = hashlib.sha256(raw).hexdigest()

    for a in active:
        for s in FIT:
            load(a, s)
        locked[a] = fit({s: bank[a, s] for s in FIT})
    for a in active:
        for s in TEST:
            if (a, s) in keys:
                load(a, s)
    backend = next(iter(backends), "unknown")
    rows = []
    for a in active:
        for s in FIT+TEST:
            if (a, s) not in bank:
                continue
            for part in PARTS:
                for t in STEPS:
                    scored = score(bank[a, s][part, t], locked[a][part, t])
                    rows.append(dict(arm=a, seed=s, backend=backend,
                                     split="fit" if s in FIT else "test", part=part,
                                     step=t, **scored, sha256=hashes[a, s]))
    return rows


def summary(xs):
    n = len(xs)
    mu = mean(xs)
    loo = [(math.fsum(xs)-x)/(n-1) for x in xs] if n > 1 else []
    return mu, sum(x > 0 for x in xs), n, loo


def render(rows, missing):
    test = [r for r in rows if r["split"] == "test"]
    lines = ["# 第 35 步以后，较早的变化还能补充新方向吗", "",
             "本项是追加探索。两分支共享第 35 批，从第 36 步起才重抽未来。"
             "各臂用 7401 至 7404 校准，只在 7405 至 7408 评价。"
             "本页只汇总冻结后的新起点。正号计数按起点计算。", ""]
    if missing:
        lines += ["**部分数据。** 缺少 " + "、".join(f"{a}-{s}" for a, s in sorted(missing))
                  + "。校准不全的臂暂不评分。", ""]
    if not test:
        return "\n".join(lines+["目前没有可评价的新起点。", ""])
    lines += [f"计算设备为 {test[0]['backend']}。单位为每图每类中心化 logits 内积，"
              "各能量与带符号内积都按半平方约定报告。所用图片及增强在所有时间点固定。", "",
              "## 第 48 步的去均值形状", "",
              "先看 H(bv) 能否超过零预测，再看双时刻相对第 35 步的增量。"
              "M_r 衡量较早一步独有方向上能重复的分量。"
              "正内积表示同向，幅度过大时收益仍可能为负。", "",
              "|臂|读数|均值|正起点|剔一均值范围|",
              "|---|---|---:|---:|---:|"]

    def panel(a, part, step):
        return [r for r in test if (r["arm"], r["part"], r["step"]) == (a, part, step)]

    def fmt(x):
        return f"{x:.5g}"

    for arm in ARMS:
        focus = panel(arm, "shape", 48)
        if not focus:
            continue
        for k in ("A", "M", "C_u", "C_v", "C_r", "M_r", "C_au", "C_bv", "C_bv_cr",
                  "H_au", "H_bv", "H_bv_cr", "gain_35_34", "gain_r"):
            mu, wins, n, loo = summary([r[k] for r in focus])
            interval = f"{fmt(min(loo))} 至 {fmt(max(loo))}" if loo else "—"
            lines.append(f"|{arm}|{k}|{fmt(mu)}|{wins}/{n}|{interval}|")
    lines += ["", "### 第 48 步逐起点核对", "",
              "|臂|起点|M|M_r|C(r)|H(au)|H(bv)|H(bv+cr)|双时刻增量|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for r in panel(arm, "shape", 48):
            values = [fmt(r[k]) for k in ("M", "M_r", "C_r", "H_au", "H_bv", "H_bv_cr", "gain_r")]
            lines.append(f"|{arm}|{r['seed']}|"+"|".join(values)+"|")
    lines += ["", "## 第 36 至 48 步的盲测均值", "",
              "u 和 v 为第 34、35 步的函数差，r 是 v−u 中垂直于 v 的部分。"
              "A 衡量给定后续时的响应，M 衡量两条后续都能重复的部分。"
              "C 是带符号半内积，H 是相对零预测的半平方风险降低。"
              "35−34 比较 bv 与 au，双−35 比较 bv+cr 与 bv。", "",
              "原始函数分成图像共有的类别平移和去掉这一平移后的形状。"
              "三种内积各自校准，收益不要求相加。每行括号内的数为严格正起点数。"]
    for arm in ARMS:
        for part in PARTS:
            sub = panel(arm, part, 48)
            if not sub:
                continue
            lines += ["", f"### {arm}　{LABELS[part]}（{len(sub)} 个新起点）", "",
                      "|步|A|M|C(u)|C(v)|C(r)|M_r|H(au)|H(bv)|H(bv+cr)|35−34|双−35|",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for t in STEPS:
                cells = [str(t)]
                sub = panel(arm, part, t)
                for k in ("A", "M", "C_u", "C_v", "C_r", "M_r", "H_au", "H_bv",
                          "H_bv_cr", "gain_35_34", "gain_r"):
                    mu, wins, _, _ = summary([r[k] for r in sub])
                    cells.append(fmt(mu) if k == "A" else f"{fmt(mu)} ({wins})")
                lines.append("|"+"|".join(cells)+"|")
    lines += ["", "## 读数边界", "",
              "四个新起点只够作探索。M_r 的总体目标是允许每个起点知道真实条件均值时，"
              "沿 r 调整幅度的最大增益。单个交叉估计可为负。"
              "双时刻增量衡量统一的校准系数在新起点的表现，不能由 M_r 的大小代替。", "",
              "这里使用同一套探针的经验图像均值。共享第 35 批后，能重复的部分也含该批与首批的交互。"
              "逐个终点分别校准不能证明二阶闭合、振动机制或长期优化收益。", "",
              "[逐起点结果和系数](response.csv)含校准和盲测两组，分列 fit、test。"
              "a、b、c 为三个倍率，C_au、C_bv 和 C_bv_cr 为缩放后的方向读数。"
              "gain_35_34 是 35−34，gain_r 是双−35。", ""]
    return "\n".join(lines)


def analyze(directory: Path, out: Path, partial=False):
    directory, out = Path(directory), Path(out)
    require(directory.is_dir(), ("missing directory", directory))
    require(out.resolve() != Path(__file__).resolve().parent,
            "use a results directory separate from RESPONSE.md")
    files = {(a, s): directory/f"conditional-{a}-{s}.json" for a, s in PANEL}
    keys = {k for k, f in files.items() if f.is_file()}
    rows = process(keys, lambda a, s: files[a, s].read_bytes(), partial)
    report = render(rows, PANEL-keys)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"response.csv").open("w", encoding="utf8", newline="") as f:
        fields = list(rows[0]) if rows else ["arm", "seed", "backend", "split", "part", "step"]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out/"response.md").write_text(report, encoding="utf8", newline="\n")
    return rows



def example(arm, seed):
    """Synthetic two-image bank. The unseen starts reverse only the r component."""
    def values(i, t):
        if t == 34:
            return (2, -1, 0, 2)
        if t == 35:
            return (1, 0, 0, 1)
        return (3, 4 if seed in FIT else -4, 1 if i == 1 else -1, 5)

    def image(components, sign):
        row = []
        for k, x in enumerate(components):
            y = x*(sign if k < 3 else 1)
            row.extend([y, -y])
        return row+[0, 0]

    functions = [[image(values(i, t), sign) for sign in (1, -1)] for i, t in ROWS]
    flat = [x+y for x, y in functions]
    common = [[(a+b)/2 for a, b in zip(x, y, strict=True)] for x, y in functions]
    gram = [[mean(a*b for a, b in zip(x, y, strict=True)) for y in flat] for x in flat]
    return dict(arm=arm, seed=seed, backend="cpu", rows=ROWS, gram=gram,
                mean=common, ce=[0]*len(ROWS), losses=[[1, 1] for _ in ROWS])


def tests():
    calls = []
    template = example("W", FIT[0])
    samples = {True: template, False: example("W", TEST[0])}

    def read(a, s):
        calls.append((a, s))
        return json.dumps(dict(samples[s in FIT], arm=a, seed=s)).encode()

    def close(x, y):
        require(math.isclose(x, y, rel_tol=1.e-11, abs_tol=1.e-12), (x, y))

    rows = process(PANEL, read, False)
    require(len(rows) == 16*3*13 and all(s in FIT for _, s in calls[:8]),
            "panel size or leakage")
    for row in rows:
        if row["part"] == "shape":
            expected = dict(A=2.6, M=2.4, M_r=1.6, a=.4, b=3., c=4., B_r=.1,
                            C_v=.3, H_bv=.9, gain_r=1.6 if row["split"] == "fit" else -4.8)
            for k, x in expected.items():
                close(row[k], x)
            close(row["H_bv_cr"], .9+expected["gain_r"])
            close(row["gap_r"], 1.6-expected["gain_r"])
        if row["part"] == "mean":
            close(row["M"], 2.5)
            close(row["gain_r"], 0.)
            close(row["M_r"], 0.)
            close(row["c"], 0.)
    # Perfectly common functions have no shape and must not create a direction.
    g = matrices(template)["mean"]
    zero = dict(template, gram=g)
    z = decode(zero)["shape", 48]
    require(not z["r_active"] and z["M_r"] == 0, "vanishing shape")
    close(z["A"], 0.)
    lines = render(rows, set())
    require("去均值形状" in lines and lines.count("|48|") == 6, "report coverage")
    calls.clear()
    partial = PANEL-{("R", FIT[-1]), ("W", TEST[0])}
    subset = process(partial, read, True)
    require(all(a == "W" for a, _ in calls) and len(subset) == 7*3*13, "partial arm")
    require("R-7404" in render(subset, PANEL-partial), "partial report")
    require(process(set(), read, True) == [], "empty partial panel")
    broken = [row.copy() for row in template["gram"]]
    broken[1][2] += 1.
    try:
        decode(dict(template, gram=broken))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted an asymmetric Gram matrix")
    print("Passed 624 synthetic rows. Held-out shape M_r=1.6, gain_r=-4.8.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("phase5/dense"))
    p.add_argument("--out", type=Path, default=Path("phase5/dense/results"))
    p.add_argument("--partial", action="store_true")
    p.add_argument("--test", "--self-test", action="store_true")
    args = p.parse_args()
    if args.test:
        tests()
        return
    rows = analyze(args.data, args.out, args.partial)
    print("Wrote", len(rows), "rows to", args.out)


if __name__ == "__main__":
    main()
