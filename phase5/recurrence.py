"""Held-out rolling AR(1) and AR(2) diagnostics. See RECURRENCE.md.

python -B -m phase5.recurrence --test
python -B -m phase5.recurrence --data phase5/dense --out phase5/dense/results
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from . import response as two
else:
    import response as two


ARMS, FIT, TEST, PARTS = two.ARMS, two.FIT, two.TEST, two.PARTS
STEPS, PANEL, LABELS = two.STEPS, two.PANEL, two.LABELS
require, mean = two.require, two.mean
INDEX = {tuple(pair): k for k, pair in enumerate(two.ROWS)}


def index(i, t):
    return INDEX[0 if t <= 35 else i, t]


def moments(samples):
    """Equal weights on starts, the two trajectories and the thirteen transitions."""
    require(set(samples) == set(FIT), "fit data must be exactly 7401..7404")
    values = []
    for s in FIT:
        g = samples[s]
        for i in (1, 2):
            for t in STEPS:
                p, q, y = index(i, t-1), index(i, t-2), index(i, t)
                values.append((g[p][p], g[q][q], g[p][q], g[p][y], g[q][y], g[y][y]))
    return tuple(mean(x) for x in zip(*values, strict=True))


def roots(a, b):
    """Roots of z**2-a*z-b. Avoid cancellation for real roots."""
    disc = a*a+4*b
    if disc < 0:
        root = complex(a/2, math.sqrt(-disc)/2)
        return root, root.conjugate()
    x = (a+math.copysign(math.sqrt(disc), a))/2
    return complex(x), complex(-b/x if x else 0.)


def solve(moment, floor):
    U, V, T, P, Q, Y = moment
    lam = P/U if U > floor else 0.
    residual = math.fsum((V, -T*T/U)) if U > floor else 0.
    if U <= floor or residual <= floor:
        a, b = lam, 0.
        status = "zero" if U <= floor else "ar1"
    else:
        b = math.fsum((Q, -lam*T))/residual
        a = math.fsum((lam, -b*T/U))
        status = "ar2"
    r1, r2 = roots(a, b)

    def loss(x, z):
        parts = (Y, -2*x*P, -2*z*Q, x*x*U, z*z*V, 2*x*z*T)
        value = math.fsum(parts)/2
        # Only a calibration squared norm can be rounded up from tiny negatives.
        require(value >= -1.e-10*max(map(abs, parts))-10*floor, "negative fitting loss")
        return max(0., value)

    return dict(lam=lam, a=a, b=b, status=status, threshold=floor,
                U=U, V=V, D=residual, D_over_V=residual/V if V > 0 and U > floor else None,
                L1=loss(lam, 0.), L2=loss(a, b),
                root1_real=r1.real, root1_imag=r1.imag,
                root2_real=r2.real, root2_imag=r2.imag, radius=max(abs(r1), abs(r2)))


def rollout(model):
    """Create all weights before looking at any held-out trajectory."""
    older, recent = (1., 0.), (0., 1.)
    coefs = {}
    for t in STEPS:
        ar1 = model["lam"]**(t-35)
        # Reuse the identical floating-point value on fallback. Otherwise a
        # power vs. repeated multiplications can turn an exact tie into a win.
        if model["b"] == 0. and model["a"] == model["lam"]:
            nxt = (0., ar1)
        else:
            nxt = tuple(model["a"]*y+model["b"]*x for x, y in zip(older, recent, strict=True))
        coefs[t] = ar1, *nxt
        require(all(math.isfinite(z) for z in coefs[t]), ("nonfinite rollout", t))
        older, recent = recent, nxt
    return coefs


def stats_for_lags(grams):
    raw = grams["raw"]
    floor = two.EPS*max(0., raw[0][0], raw[1][1])
    return {(part, t): two.observe(grams[part], t, floor) for part in PARTS for t in STEPS}


def calibrate(training):
    require(set(training) == set(FIT), "only use the four calibration starts")
    data = {p: moments({s: training[s][p] for s in FIT}) for p in PARTS}
    floor = 1.e-12*max(0., data["raw"][0], data["raw"][1])
    models = {p: solve(data[p], floor) for p in PARTS}
    weights = {p: rollout(models[p]) for p in PARTS}
    separate = two.fit({s: stats_for_lags(training[s]) for s in FIT})
    return models, weights, separate


def forecast(metrics, uv, rolling, separate):
    """No held-out row other than 34, 35 and the requested target enters scoring."""
    row = metrics
    lam_power, alpha, beta = rolling
    _, k, c = separate
    active = bool(row["r_active"])
    coefficients = dict(ar1_v=lam_power, ar2_u=alpha, ar2_v=beta, lag_b=k,
                        lag_c=c, lag_u=-c if active else 0.,
                        lag_v=k+(c*row["projection"] if active else 0.))
    result = {name: row[name] for name in ("A", "M", "AM")}

    def record(name, B, C):
        H = 2*C-B
        result.update({f"B_{name}": B, f"C_{name}": C, f"H_{name}": H,
                       f"R_{name}": row["M"]-H, f"path_{name}": row["A"]-H})

    record("zero", 0., 0.)
    record("ar1", lam_power*lam_power*row["B_v"], lam_power*row["C_v"])
    norm = math.fsum((alpha*alpha*row["B_u"], beta*beta*row["B_v"], alpha*beta*uv))
    record("ar2", norm, math.fsum((alpha*row["C_u"], beta*row["C_v"])))
    lag = two.score(row, separate)
    record("lag", lag["B_bv_cr"], lag["C_bv_cr"])
    result["gain_21"] = result["H_ar2"]-result["H_ar1"]
    result["gain_2lag"] = result["H_ar2"]-result["H_lag"]
    require(all(math.isfinite(v) for v in result.values()), "nonfinite prediction score")
    return coefficients, result


def evaluate(grams, calibration, metadata):
    models, weights, separate = calibration
    obs = stats_for_lags(grams)
    rows = []
    for part in PARTS:
        info = dict(**metadata, part=part, **models[part])
        series = []
        for t in STEPS:
            coeff, metrics = forecast(obs[part, t], grams[part][0][1], weights[part][t],
                                      separate[part, t])
            series.append(metrics)
            rows.append(dict(**info, step=t, **coeff, **metrics))
        totals = {name: mean(item[name] for item in series) for name in series[0]}
        rows.append(dict(**info, step="all", **dict.fromkeys(coeff), **totals))
    return rows


def process(keys, read, partial):
    require(keys <= PANEL, ("unexpected panel", keys-PANEL))
    require(partial or keys == PANEL, ("missing starts", sorted(PANEL-keys)))
    active = [a for a in ARMS if all((a, s) in keys for s in FIT)]
    backends, hashes, locked = set(), {}, {}

    def load(arm, seed):
        raw = read(arm, seed)
        job = json.loads(raw)
        require(job["arm"] == arm and type(job["seed"]) is int and job["seed"] == seed,
                ("wrong input identity", arm, seed))
        require(job["backend"] in ("cpu", "cuda"), "unknown device")
        backends.add(job["backend"])
        require(len(backends) == 1, "do not combine devices")
        hashes[arm, seed] = hashlib.sha256(raw).hexdigest()
        return two.matrices(job)

    # No test file is opened until both the recurrent and lag-wise rules are fixed.
    for a in active:
        locked[a] = calibrate({s: load(a, s) for s in FIT})
    rows = []
    backend = next(iter(backends), "unknown")
    for a in active:
        fit_id = hashlib.sha256("".join(hashes[a, s] for s in FIT).encode()).hexdigest()
        for s in TEST:
            if (a, s) in keys:
                grams = load(a, s)
                meta = dict(arm=a, seed=s, backend=backend, fit_sha256=fit_id,
                            test_sha256=hashes[a, s])
                rows.extend(evaluate(grams, locked[a], meta))
    return rows, {a: locked[a][0] for a in active}


def fmt(x):
    return "—" if x is None else f"{x:.5g}"


def roots_text(model):
    def render(k):
        real, imag = model[f"root{k}_real"], model[f"root{k}_imag"]
        return fmt(real)+(f"{imag:+.5g}i" if imag else "")
    return f"{render(1)}，{render(2)}"


def render(rows, models, missing):
    lines = ["# 两个时刻能否支持连续十三步外推", "",
             "W 为预热 AdamW，R 为 RAdam。每臂每种内积只在 7401 至 7404 拟合一次递推。"
             "在 7405 至 7408 只从第 34、35 步出发滚动预测，途中没有用实测值纠正。"
             "对照是使用同两个初值、按终点分别校准的双时刻预测。", ""]
    if missing:
        lines += ["**部分数据。** 缺少 " + "、".join(f"{a}-{s}" for a, s in sorted(missing))
                  + "。校准不全的臂不评分。", ""]
    if not rows:
        return "\n".join(lines+["尚无可评价的新起点。", ""])
    lines += [f"设备为 {rows[0]['backend']}。所有能量以每图每类中心化 logits 的半平方为单位。"
              "H 表示相对零预测的风险降低，越大越好。H1、H2、HL 分别对应一阶、二阶、分时距。"
              "整段先在每个新起点内平均第 36 至 48 步，再按起点等权。", "",
              "## 盲测重点　去掉共同类别偏移后的形状", "",
              "|臂|时段|指标|均值|正起点|剔一均值范围|", "|---|---|---|---:|---:|---:|"]

    def panel(a, p, t):
        return [r for r in rows if r["arm"] == a and r["part"] == p and r["step"] == t]

    windows = [(48, "第 48 步"), ("all", "整段")]
    metrics = [("M", "跨后续 M"), ("H_ar1", "H1"), ("H_ar2", "H2"), ("H_lag", "HL"),
               ("gain_21", "H2−H1"), ("gain_2lag", "H2−HL")]
    for a in ARMS:
        for t, name in windows:
            sub = panel(a, "shape", t)
            if sub:
                for key, title in metrics:
                    mu, wins, n, loo = two.summary([r[key] for r in sub])
                    interval = f"{fmt(min(loo))} 至 {fmt(max(loo))}" if loo else "—"
                    lines.append(f"|{a}|{name}|{title}|{fmt(mu)}|{wins}/{n}|{interval}|")
    lines += ["", "## 校准出的递推系数和根", "",
              "λ 是一阶系数。二阶用最近值乘 a 加更早值乘 b，根满足 z²−az−b=0。"
              "D/V 是较早时刻剔除最近时刻方向后的能量占比。L1、L2 仅为校准集单步半平方损失。"
              "若退回一阶，多出的零根只来自二阶写法。", "",
              "|臂|函数分量|λ|a|b|两根|最大模|D/V|L1|L2|采用|",
              "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    for a, items in models.items():
        for p, model in items.items():
            values = [a, LABELS[p]]+[fmt(model[k]) for k in ("lam", "a", "b")]
            values += [roots_text(model)]+[fmt(model[k]) for k in ("radius", "D_over_V", "L1", "L2")]
            lines.append("|"+"|".join(values+[model["status"]])+"|")
    lines += ["", "## 盲测逐起点的形状预报", "",
              "|臂|起点|时段|M|H1|H2|HL|H2−H1|H2−HL|",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        for t, name in windows:
            for r in panel(a, "shape", t):
                lines.append(f"|{a}|{r['seed']}|{name}|"+"|".join(fmt(r[k]) for k, _ in metrics)+"|")
    lines += ["", "## 各时距的滚动外推", "",
              "A 是给定后续时的半平方响应，M 是跨两个独立后续的半内积。"
              "第 35 批在两个后续共享。括号中为严格正起点数。"]
    for a in ARMS:
        for p in PARTS:
            n = len(panel(a, p, "all"))
            if not n:
                continue
            lines += ["", f"### {a}　{LABELS[p]}（{n} 个新起点）", "",
                      "|步|A|M|H1|H2|HL|H2−H1|H2−HL|",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for t in (*STEPS, "all"):
                sub = panel(a, p, t)
                cells = ["整段" if t == "all" else str(t), fmt(mean(r["A"] for r in sub))]
                for k, _ in metrics:
                    mu, wins, _, _ = two.summary([r[k] for r in sub])
                    cells.append(f"{fmt(mu)} ({wins})")
                lines.append("|"+"|".join(cells)+"|")
    lines += ["", "## 解释范围", "",
              "共享递推与分时距模型的拟合目标和参数个数不同。校准时单步损失降低，"
              "不保证在新起点的多步滚动误差降低。每臂至多四个新起点，所有时间点都属于同一组轨迹。", "",
              "复根描述拟合出来的标量递推。一阶平面旋转也满足二阶标量关系。"
              "据此尚不能确定网络状态维数、振动模态、低维闭合或随机稳定性。", "",
              "[逐起点结果](recurrence.csv)保留各时距权重、系数、根和各预测的半内积 C、"
              "半能量 B、收益 H、交叉风险 R 与平均路径半平方误差 path。"
              "step 为 all 的行只汇总得分。", ""]
    return "\n".join(lines)


def analyze(directory: Path, out: Path, partial=False):
    directory, out = Path(directory), Path(out)
    require(directory.is_dir(), ("missing directory", directory))
    require(out.resolve() != Path(__file__).resolve().parent,
            "use a results directory separate from RECURRENCE.md")
    paths = {(a, s): directory/f"conditional-{a}-{s}.json" for a, s in PANEL}
    keys = {k for k in paths if paths[k].is_file()}
    rows, models = process(keys, lambda a, s: paths[a, s].read_bytes(), partial)
    report = render(rows, models, PANEL-keys)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"recurrence.csv").open("w", encoding="utf8", newline="") as f:
        fields = list(rows[0]) if rows else ["arm", "seed", "backend", "part", "step"]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out/"recurrence.md").write_text(report, encoding="utf8", newline="\n")
    return rows



def synthetic(arm, seed, corrupt=False):
    """A first-order planar rotation for shape, geometric decay for the mean."""
    functions, means = [], []
    for i, t in two.ROWS:
        phase = (t-34) % 4
        p, q = ((1, 0), (0, 1), (-1, 0), (0, -1))[phase]
        h = .5**(t-34)
        if corrupt and 36 <= t < 48:
            p, q, h = (i+1)*.35, -t*.05, 1.
        common = [0., 0., 0., 0., h, -h, 0., 0., 0., 0.]
        shape = [p, -p, q, -q]+[0.]*6
        means.append(common)
        functions.append([a+sign*b for sign in (1, -1)
                          for a, b in zip(common, shape, strict=True)])
    gram = [[mean(x*y for x, y in zip(a, b, strict=True)) for b in functions] for a in functions]
    return json.dumps(dict(arm=arm, seed=seed, backend="cpu", rows=two.ROWS, gram=gram,
                           mean=means, losses=[[2., 2.]]*28, ce=[0.]*28)).encode()


def tests():
    def close(x, y):
        require(math.isclose(x, y, abs_tol=1.e-12, rel_tol=1.e-11), (x, y))

    order = []

    def read(a, s):
        order.append(s)
        return synthetic(a, s)

    rows, models = process(PANEL, read, False)
    require(len(rows) == 336 and all(s in FIT for s in order[:8]), "data split")
    for model in models.values():
        m, h = model["mean"], model["shape"]
        require(m["status"] == "ar1" and h["status"] == "ar2", (m, h))
        close(m["lam"], .5)
        close(h["lam"], 0.)
        close(h["a"], 0.)
        close(h["b"], -1.)
        close(h["root1_imag"], 1.)
        close(h["root2_imag"], -1.)
        close(h["L1"], .1)
        close(h["L2"], 0.)
    for r in rows:
        if r["part"] == "shape":
            close(r["H_ar2"], .1)
            close(r["gain_21"], .1)
            close(r["gain_2lag"], 0.)
        if r["part"] == "mean":
            close(r["R_ar1"], 0.)
            close(r["gain_21"], 0.)
        require(r["path_ar2"] > -1.e-12, "negative empirical path error")
    changed, _ = process(PANEL, lambda a, s: synthetic(a, s, s in TEST), False)
    require(any(x["A"] != y["A"] for x, y in zip(rows, changed, strict=True)), "unchanged test")
    for x, y in zip(rows, changed, strict=True):
        if x["step"] == 48:
            require(all(x[k] == y[k] for k in x if k != "test_sha256"), "teacher forcing")
    require(render(rows, models, set()).count("|整段|") >= 6, "missing results")
    zero = solve((0.,)*6, 0.)
    require(zero["status"] == "zero" and not any(rollout(zero)[48]), "zero input")
    tied = solve((1., 4., 2., .7, 1.4, .49), 1.e-12)
    require(all(x == z and y == 0. for x, y, z in rollout(tied).values()), "fallback tie")
    small = PANEL-{("W", FIT[-1]), ("R", TEST[0])}
    sub, _ = process(small, read, True)
    require(len(sub) == 3*3*14 and all(r["arm"] == "R" for r in sub), "partial panel")
    print("Passed rotation, rank fallback, 336 rows and held-out intermediate replacement.")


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
