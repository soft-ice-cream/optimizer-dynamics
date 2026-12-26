"""One signed stiffness with the optimizer's prescribed, varying momentum factors.

python -B -m phase5.mechanical --test
python -B -m phase5.mechanical --data phase5/dense --out phase5/dense/results
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from . import recurrence as ar
    from . import response as two
else:
    import recurrence as ar
    import response as two


ARMS, PARTS, STEPS = two.ARMS, two.PARTS, two.STEPS
FIT, TEST, PANEL = two.FIT, two.TEST, two.PANEL
mean, require = two.mean, two.require
B1, B2 = .9, .999
FOCUS = ("shape", "mean")
SCORES = ("H_mech", "H_ar1", "H_ar2", "gain_m1", "gain_m2")


def schedule(arm):
    """p_t uses the step just completed. W warms up, R is already rectified."""
    require(arm in ARMS, "unknown optimizer")
    p = {}
    for t in range(35, 49):
        eta, r = .001*(t/225), 1.
        if arm == "R":
            eta = .001
            inf = 2/(1-B2)-1
            nu = inf-2*t*B2**t/(1-B2**t)
            require(nu > 5., "unrectified step outside the protocol")
            r = math.sqrt((nu-4)*(nu-2)*inf/((inf-4)*(inf-2)*nu))
        p[t] = eta*r*math.sqrt(1-B2**t)/(1-B1**t)*B2**(-(t-34)/2)
    return {t: (p[t], p[t]/p[35], B1*p[t]/p[t-1]) for t in STEPS}


def stiffness(samples, factors, floor):
    """Regress the departure from inertial motion on q times the recent state."""
    require(set(samples) == set(FIT), "use exactly the four calibration starts")
    equations = []
    for s in FIT:
        g = samples[s]
        for i in (1, 2):
            for t in STEPS:
                a, b, y = (ar.index(i, t-dt) for dt in (1, 2, 0))
                _, q, rho = factors[t]
                equations.append((q, rho, g[a][a], g[a][b], g[b][b], g[a][y], g[b][y], g[y][y]))
    require(len(equations) == 104, "wrong transition count")
    numerator = mean(q*math.fsum(((1+r)*aa, -r*ab, -ay)) for q, r, aa, ab, _, ay, _, _ in equations)
    denom = mean(q*q*aa for q, _, aa, *_ in equations)
    active = denom > floor
    kappa = numerator/denom if active else 0.
    errors, scales = [], []
    for q, r, aa, ab, bb, ay, by, yy in equations:
        a = 1+r-kappa*q
        terms = (yy, a*a*aa, r*r*bb, -2*a*ay, 2*r*by, -2*a*r*ab)
        errors.append(math.fsum(terms)/2)
        scales.append(max(map(abs, terms)))
    loss = mean(errors)
    require(loss >= -1.e-10*mean(scales)-10*floor, "negative calibration squared norm")
    return dict(kappa=kappa, identified=int(active), numerator=numerator, denom=denom,
                threshold=floor, L_mech=max(0., loss))


def rollout(kappa, factors, reference):
    """Every entry is fixed before any test trajectory is opened."""
    old, recent = (1., 0.), (0., 1.)
    weights = {}
    for t in STEPS:
        p, q, rho = factors[t]
        a = 1+rho-kappa*q
        nxt = tuple(a*x-rho*y for x, y in zip(recent, old, strict=True))
        lam_t, alpha, beta = reference[t]
        weights[t] = dict(p=p, q=q, rho=rho, mech_u=nxt[0], mech_v=nxt[1],
                          ar1_v=lam_t, ar2_u=alpha, ar2_v=beta)
        require(all(math.isfinite(v) for v in weights[t].values()), ("nonfinite prediction", t))
        old, recent = recent, nxt
    return weights


def calibrate(arm, training):
    require(set(training) == set(FIT), "no test inputs in calibration")
    samples = {p: {s: training[s][p] for s in FIT} for p in PARTS}
    moments = {p: ar.moments(samples[p]) for p in PARTS}
    floor = 1.e-12*max(0., moments["raw"][0], moments["raw"][1])
    factors = schedule(arm)
    models, weights = {}, {}
    for part in PARTS:
        mech = stiffness(samples[part], factors, floor)
        base = ar.solve(moments[part], floor)
        models[part] = dict(**mech, lam=base["lam"], a=base["a"], b=base["b"],
                            status_ar=base["status"], L1=base["L1"], L2=base["L2"])
        weights[part] = rollout(mech["kappa"], factors, ar.rollout(base))
    return models, weights


def score(g, t, weights):
    """Use just rows 34, 35 and the two targets for this horizon."""
    i, j = ar.index(1, t), ar.index(2, t)
    out = dict(A=(g[i][i]+g[j][j])/4, M=g[i][j]/2)
    Bu, Bv, uv = g[0][0]/2, g[1][1]/2, g[0][1]
    Cu, Cv = (g[0][i]+g[0][j])/4, (g[1][i]+g[1][j])/4
    for name in ("mech", "ar1", "ar2"):
        a, b = weights.get(name+"_u", 0.), weights[name+"_v"]
        B = math.fsum((a*a*Bu, b*b*Bv, a*b*uv))
        C = math.fsum((a*Cu, b*Cv))
        H = 2*C-B
        out.update({f"B_{name}": B, f"C_{name}": C, f"H_{name}": H,
                    f"R_{name}": out["M"]-H, f"path_{name}": out["A"]-H})
    out.update(gain_m1=out["H_mech"]-out["H_ar1"], gain_m2=out["H_mech"]-out["H_ar2"])
    require(all(math.isfinite(x) for x in out.values()), "nonfinite score")
    return out


def process(keys, read, partial=False):
    require(keys <= PANEL and (partial or keys == PANEL), "unexpected or missing starts")
    active = [a for a in ARMS if all((a, s) in keys for s in FIT)]
    devices, hashes, models, weights = set(), {}, {}, {}

    def load(a, s):
        raw = read(a, s)
        job = json.loads(raw)
        require(job["arm"] == a and type(job["seed"]) is int and job["seed"] == s, (a, s))
        devices.add(job["backend"])
        require(len(devices) == 1 and devices <= {"cpu", "cuda"}, "unknown or mixed devices")
        hashes[a, s] = hashlib.sha256(raw).hexdigest()
        return two.matrices(job)

    for a in active:
        models[a], weights[a] = calibrate(a, {s: load(a, s) for s in FIT})
    rows = []
    for a in active:
        fit_id = hashlib.sha256("".join(hashes[a, s] for s in FIT).encode()).hexdigest()
        for s in TEST:
            if (a, s) not in keys:
                continue
            grams = load(a, s)
            for part in PARTS:
                info = dict(arm=a, seed=s, backend=next(iter(devices)), part=part,
                            fit_sha256=fit_id, test_sha256=hashes[a, s], **models[a][part])
                series = []
                for t in STEPS:
                    pred = weights[a][part][t]
                    values = score(grams[part], t, pred)
                    series.append(values)
                    rows.append(dict(**info, step=t, **pred, **values))
                totals = {k: mean(z[k] for z in series) for k in series[0]}
                rows.append(dict(**info, step="all", **dict.fromkeys(pred), **totals))
    return rows, models


def fmt(x):
    return f"{x:.6g}"


def render(rows, models, missing):
    lines = ["# 由步长与动量约束的滚动预报", "",
             "本项在看过 R 的 7402、7403 校准记录后追加，属于探索。每个优化器、每种分量"
             "只用 7401 至 7404 拟合一个刚度 κ。评价只用 7405 至 7408，从第 34、35 步开始"
             "连续外推 13 步。中途没有用实测变化修正预报。", ""]
    if missing:
        lines += ["**部分数据。** 缺少 " + "、".join(f"{a}-{s}" for a, s in sorted(missing))
                  + "。跳过校准不全的臂。", ""]
    if not rows:
        return "\n".join(lines+["尚无可评分的评价起点。", ""])
    lines += [f"设备为 {rows[0]['backend']}。H 为相对零预报的半平方误差降低。"
              "Hm、H1、H2 分别使用单刚度递推、一阶 AR 和二阶 AR。"
              "正差表示单刚度递推的误差较小。量纲为每图每类中心化 logits 的平方。", "",
              "## 第 48 步和第 36 至 48 步的平均表现", "",
              "各起点先对整段 13 个时刻等权平均，再求起点均值。括号内为严格正起点数。", "",
              "|分量|臂|时段|起点数|Hm|H1|H2|Hm−H1|Hm−H2|",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]

    def select(a, p, t):
        return [v for v in rows if (v["arm"], v["part"], v["step"]) == (a, p, t)]

    def cell(panel, key):
        mu, wins, _, _ = two.summary([v[key] for v in panel])
        return f"{fmt(mu)} ({wins})"

    focus = [(p, a, text, select(a, p, t)) for p in FOCUS for a in ARMS
             for t, text in ((48, "第 48 步"), ("all", "整段")) if select(a, p, t)]
    for p, a, text, sub in focus:
        vals = [two.LABELS[p], a, text, str(len(sub))]+[cell(sub, k) for k in SCORES]
        lines.append("|"+"|".join(vals)+"|")
    lines += ["", "## 剔去任一起点后的均值范围", "",
              "|分量|臂|时段|Hm|Hm−H1|Hm−H2|", "|---|---|---|---:|---:|---:|"]
    for p, a, text, sub in focus:
        vals = [two.LABELS[p], a, text]
        for key in ("H_mech", "gain_m1", "gain_m2"):
            loo = two.summary([v[key] for v in sub])[-1]
            vals.append(f"{fmt(min(loo))} 至 {fmt(max(loo))}" if loo else "—")
        lines.append("|"+"|".join(vals)+"|")
    lines += ["", "## 校准系数与单步损失", "",
              "κ 可正可负。λ 为一阶系数，a、b 为常系数二阶模型的最近和较早一步权重。"
              "Lm、L1、L2 是对应的单步半均方误差，均只在校准集上计算。", "",
              "|臂|分量|κ|可识别|λ|a|b|Lm|L1|L2|",
              "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for a, model in models.items():
        for p, m in model.items():
            vals = [a, two.LABELS[p], fmt(m["kappa"]), "是" if m["identified"] else "否"]
            vals.extend(fmt(m[k]) for k in ("lam", "a", "b", "L_mech", "L1", "L2"))
            lines.append("|"+"|".join(vals)+"|")
    lines += ["", "## 各时距的外推", "",
              "M 为跨后续半内积。两条后续共享第 35 批，固定相同读出。"]
    for a in ARMS:
        for p in (*FOCUS, "raw"):
            count = len(select(a, p, 48))
            if not count:
                continue
            lines += ["", f"### {a}　{two.LABELS[p]}（{count} 个新起点）", "",
                      "|步|M|Hm|H1|H2|Hm−H1|Hm−H2|", "|---:|---:|---:|---:|---:|---:|---:|"]
            for t in (*STEPS, "all"):
                sub = select(a, p, t)
                vals = ["整段" if t == "all" else str(t)]+[cell(sub, k) for k in ("M", *SCORES)]
                lines.append("|"+"|".join(vals)+"|")
    lines += ["", "## 解释范围", "",
              "单刚度预报把分母自由衰减、固定读出雅可比、标量梯度反馈合并为一个可检验近似。"
              "落后于对照不能单独定位哪条假设失效。领先也不能证明网络存在振动模态或二阶闭合。"
              "只有四个评价起点时，逐时读数仍属于同一批轨迹。", "",
              "[逐起点结果](mechanical.csv)保存滚动权重、各时距得分及校准来源摘要。"
              "step 为 all 的行保留固定系数并汇总得分，逐步权重留空。", ""]
    return "\n".join(lines)


def analyze(directory, out, partial=False):
    directory, out = Path(directory), Path(out)
    require(directory.is_dir(), ("missing directory", directory))
    require(out.resolve() != Path(__file__).resolve().parent,
            "use a results directory separate from MECHANICAL.md")
    files = {(a, s): directory/f"conditional-{a}-{s}.json" for a, s in PANEL}
    keys = {k for k, f in files.items() if f.is_file()}
    rows, models = process(keys, lambda a, s: files[a, s].read_bytes(), partial)
    report = render(rows, models, PANEL-keys)
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["arm", "seed", "backend", "part", "step"]
    with (out/"mechanical.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out/"mechanical.md").write_text(report, encoding="utf8", newline="\n")
    return rows


def synthetic(arm, seed, change_middle=False):
    """Direct first-moment simulation. Two image signs separate mean and shape."""
    def unit_step(t):
        # Compute the update in its bias-corrected form, without the p/q recurrence.
        eta = .001*t/225 if arm == "W" else .001
        bias = 1-.999**t
        variance = 4*.999**(t-34)/bias
        size = eta/(1-.9**t)/math.sqrt(variance)
        if arm == "R":
            nu = 1999-2*t*.999**t/bias
            size *= math.sqrt((1-4/nu)*(nu-2)/((1-4/1999)*1997))
        return size

    def direct(x, v, kappa):
        curve = {34: x, 35: v}
        m = (x-v)/unit_step(35)
        slope = kappa/(.1*unit_step(35))
        for t in STEPS:
            m = .9*m+.1*slope*curve[t-1]
            curve[t] = curve[t-1]-unit_step(t)*m
        return curve

    s = seed-7400
    shape = direct(1.+.04*s, .6-.07*s, .14)
    shift = direct(.2+.03*s, .3+.02*s, -.018)
    mu, functions = [], []
    for i, t in two.ROWS:
        x, y = shape[t], shift[t]
        if change_middle and 36 <= t < 48:
            x, y = .12*t-i, .05*t+i
        mu.append([y, -y]+[0.]*8)
        functions.append([val for sign in (1., -1.) for val in (y, -y, sign*x, -sign*x, 0., 0., 0., 0., 0., 0.)])
    g = [[mean(a*b for a, b in zip(x, y, strict=True)) for y in functions] for x in functions]
    return json.dumps(dict(arm=arm, seed=seed, backend="cpu", rows=two.ROWS, gram=g, mean=mu,
                           ce=[0.]*28, losses=[[2., 2.]]*28)).encode()


def tests():
    def close(x, y, absolute=1.e-12):
        require(math.isclose(x, y, rel_tol=2.e-11, abs_tol=absolute), (x, y))

    # Benchmarks calculated separately in 50-digit decimal arithmetic.
    for a, p48, q48, rho48 in (("W", 4.6817516492669545e-5, 1.581045587092047, .928448801326529),
                              ("R", 3.177609863131527e-5, 1.383196880855141, .919965382207822)):
        for x, y in zip(schedule(a)[48], (p48, q48, rho48), strict=True):
            close(x, y, 1.e-17)
    order = []

    def read(a, s):
        order.append((a, s))
        return synthetic(a, s)

    rows, models = process(PANEL, read)
    require(len(rows) == 336 and len(order) == 16 and all(s in FIT for _, s in order[:8]),
            "wrong panel or test data opened before calibration")
    for groups in models.values():
        for part, expected in (("shape", .14), ("mean", -.018)):
            close(groups[part]["kappa"], expected)
            close(groups[part]["L_mech"], 0.)
    refs, _ = ar.process(PANEL, synthetic, False)
    for r, ref in zip(rows, refs, strict=True):
        for k in ("arm", "seed", "step", "part", "fit_sha256", "test_sha256", "H_ar1", "H_ar2"):
            require(r[k] == ref[k], ("different baseline", k))
        if r["part"] in FOCUS:
            close(r["H_mech"], r["M"])
            close(r["path_mech"], 0.)
    changed, fixed = process(PANEL, lambda a, s: synthetic(a, s, s in TEST))
    require(fixed == models and any(x["A"] != y["A"] for x, y in zip(rows, changed, strict=True)),
            "test intervention or model freeze failed")
    for x, y in zip(rows, changed, strict=True):
        if x["step"] == 48:
            require(all(x[k] == y[k] for k in x if k != "test_sha256"), "intermediate test leakage")
    zero = [[0.]*28 for _ in two.ROWS]
    inactive = stiffness(dict.fromkeys(FIT, zero), schedule("W"), 0.)
    require(inactive["kappa"] == 0. and not inactive["identified"], "zero energy fallback")
    partial = PANEL-{("R", FIT[1]), ("W", TEST[-1])}
    order.clear()
    sub, _ = process(partial, read, True)
    require(len(sub) == 3*3*14 and all(a == "W" for a, _ in order), "partial calibration")
    require(process(set(), read, True) == ([], {}), "empty input")
    require(render(rows, models, set()).count("|48|") == 6, "missing time profile")
    print("336 synthetic rows passed, including signed stiffness, AR parity and intermediate replacement.")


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
