"""Necessary conditions for a single impulse mode. See MODES.md.

python -B -m phase5.mode_test --test
python -B -m phase5.mode_test --data phase5/dense --out phase5/dense/results
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from . import mechanical as mech
    from . import response as two
else:
    import mechanical as mech
    import response as two


B1, B2 = mech.B1, mech.B2
require, mean = two.require, two.mean
TIMES = tuple(range(35, 49))
SIGN_FLOOR = 1.e-10


def scale(arm, t):
    """Raw v_34 with free exponential decay, as in MECHANICAL.md."""
    require(arm in two.ARMS and 34 <= t <= 48, (arm, t))
    eta, r = .001*(t/225), 1.
    if arm == "R":
        eta = .001
        inf = 2/(1-B2)-1
        nu = inf-2*t*B2**t/(1-B2**t)
        require(nu > 5, "unrectified RAdam")
        r = math.sqrt((nu-4)*(nu-2)*inf/((inf-4)*(inf-2)*nu))
    return eta*r*math.sqrt(1-B2**t)/(1-B1**t)*B2**(-(t-34)/2)


def schedule(arm):
    p34, p35 = scale(arm, 34), scale(arm, 35)
    factors = {35: (p35, 1., B1*p35/p34), **mech.schedule(arm)}
    for t in TIMES:
        p, q, rho = factors[t]
        require(math.isclose(p, scale(arm, t), rel_tol=1.e-13)
                and math.isclose(q, p/p35, rel_tol=1.e-13)
                and math.isclose(rho, B1*p/scale(arm, t-1), rel_tol=1.e-13),
                ("normalization drift", arm, t))
    return factors


def trajectory(kappa, factors):
    """Leading minors, starting with the empty determinant f_34 = 1."""
    older, current = 0., 1.
    path = [current]
    for t in TIMES:
        _, q, rho = factors[t]
        older, current = current, (1+rho-kappa*q)*current-rho*older
        require(math.isfinite(current), ("nonfinite impulse response", kappa, t))
        path.append(current)
    return path


def sturm_count(kappa, factors):
    # Exact zero in the interior has opposite neighbours. A terminal zero is
    # excluded: count eigenvalues strictly smaller than the shift.
    signs = [v > 0 for v in trajectory(kappa, factors) if v != 0]
    return sum(a != b for a, b in zip(signs, signs[1:]))


def eigenvalues(factors):
    """Bisection for T f = lambda Q f, with Q=diag(q_t) positive."""
    require(sturm_count(0., factors) == 0, "expected a positive definite pencil")
    upper = 1.
    while sturm_count(upper, factors) < len(TIMES):
        upper *= 2
    values = []
    for k in range(1, len(TIMES)+1):
        lo, hi = 0., upper
        for _ in range(64):
            mid = (lo+hi)/2
            if sturm_count(mid, factors) < k:
                lo = mid
            else:
                hi = mid
        values.append((lo+hi)/2)
    require(all(a < b for a, b in zip(values, values[1:])), "eigenvalue order")
    return values


def bounds(count, factors, spectrum):
    """A missing endpoint denotes infinity, so the CSV remains finite."""
    low = spectrum[count-1] if count else None
    high = spectrum[count] if count < len(spectrum) else None
    f = 1+factors[35][2]
    return low, high, (f-high if high is not None else None), (f-low if low is not None else None)


def sign_info(path):
    text = "".join("0" if abs(x) <= SIGN_FLOOR else ("+" if x > 0 else "-") for x in path)
    return text, None if "0" in text else sum(a != b for a, b in zip(text, text[1:]))


SUMMARY = ("z", "kappa35", "kappa_low", "kappa_high", "z_low", "z_high",
           "sign1", "sign2", "sign_mean", "sign_model", "n1", "n2", "n_mean",
           "n_model", "count_match", "timing_match", "orth35", "orth48",
           "orth_avg", "z_margin")
DETAIL = tuple(f"{col}_{t}" for t in two.STEPS for col in ("f1", "f2", "fbar", "model", "orth"))


def measure(g, floor, factors, spectrum):
    u2 = g[0][0]
    row = dict(u2=u2, floor=floor, active=int(u2 > floor))
    row.update(dict.fromkeys(SUMMARY+DETAIL))
    if not row["active"]:
        return row
    z = g[0][1]/u2
    kappa = 1+factors[35][2]-z
    model = trajectory(kappa, factors)
    y1, y2, average = [1., z], [1., z], [1., z]
    orth = []
    for t in two.STEPS:
        i, j = mech.ar.index(1, t), mech.ar.index(2, t)
        a, b = g[0][i]/u2, g[0][j]/u2
        y1.append(a)
        y2.append(b)
        average.append((a+b)/2)
        orth.append(g[i][j]/u2-a*b)
        row.update({f"f1_{t}": a, f"f2_{t}": b, f"fbar_{t}": average[-1],
                    f"model_{t}": model[t-34], f"orth_{t}": orth[-1]})
    row.update(z=z, kappa35=kappa, orth35=g[1][1]/u2-z*z,
               orth48=orth[-1], orth_avg=mean(orth))
    for path, suffix in ((y1, "1"), (y2, "2"), (average, "_mean"), (model, "_model")):
        row["sign"+suffix], row["n"+suffix] = sign_info(path)
    n = row["n_mean"]
    if n is None:
        return row
    lo, hi, left, right = bounds(n, factors, spectrum)
    row.update(kappa_low=lo, kappa_high=hi, z_low=left, z_high=right)
    margin = min(z-left if left is not None else math.inf,
                 right-z if right is not None else math.inf)
    row["z_margin"] = margin
    if row["n_model"] is not None:
        row.update(count_match=int(margin > 0), timing_match=int(row["sign_mean"] == row["sign_model"]))
        require(row["count_match"] == int(n == row["n_model"]), "Sturm count mismatch")
    return row


def process(keys, read, partial=False):
    require(keys <= two.PANEL and (partial or keys == two.PANEL), "missing or unexpected record")
    by_arm = {}
    for a in two.ARMS:
        f = schedule(a)
        by_arm[a] = f, eigenvalues(f)
    rows, devices = [], set()
    for a in two.ARMS:
        for s in two.FIT+two.TEST:
            if (a, s) not in keys:
                continue
            source = read(a, s)
            job = json.loads(source)
            require(job["arm"] == a and type(job["seed"]) is int and job["seed"] == s, (a, s))
            devices.add(job["backend"])
            require(len(devices) == 1 and devices <= {"cpu", "cuda"}, "unknown or mixed devices")
            grams = two.matrices(job)
            raw, (f, eig) = grams["raw"], by_arm[a]
            floor = 1.e-12*max(0., raw[0][0], raw[1][1])
            for part in two.PARTS:
                metrics = measure(grams[part], floor, f, eig)
                rows.append(dict(arm=a, seed=s, backend=job["backend"], part=part,
                                 split="fit" if s in two.FIT else "test",
                                 p34=scale(a, 34), p35=f[35][0], rho35=f[35][2],
                                 **metrics, sha256=hashlib.sha256(source).hexdigest()))
    return rows, by_arm


def fmt(x):
    return "—" if x is None else f"{x:.6g}"


def flag(x):
    return "—" if x is None else ("是" if x else "否")


def render(rows, by_arm, missing):
    lines = ["# 第 35 步投影能解释其后几次变号吗", "",
             "看过 R 的 7402、7403 校准轨迹后追加的探索性检查。"
             "每个起点独立计算，不用别的起点拟合。W 为预热 AdamW，R 为 RAdam。"
             "两条后续共享第 35 批，投影先平均再计数。", ""]
    if missing:
        lines += ["**部分数据。** 缺少 " + "、".join(f"{a}-{s}" for a, s in sorted(missing))
                  + "。只列已到的起点。", ""]
    if not rows:
        return "\n".join(lines+["尚无记录。", ""])
    lines += [f"设备为 {rows[0]['backend']}。若第 35 步起同一刚度始终成立，"
              "首投影 z 就确定一条倍率序列。次数相容要求 z 位于对应开区间内，"
              "时刻相容还要求每一步的符号都匹配。二者都不能单独证明欠阻尼。", "",
              "## 恰好两次变号的必要条件", "",
              "|臂|ρ₃₅|第二特征值|第三特征值|首投影 z 的必要区间|",
              "|---|---:|---:|---:|---|"]
    for a, (f, eig) in by_arm.items():
        lo, hi, left, right = bounds(2, f, eig)
        lines.append(f"|{a}|{fmt(f[35][2])}|{fmt(lo)}|{fmt(hi)}|({fmt(left)}, {fmt(right)})|")
    lines += ["", "## 按原始分组列出的相容数", "",
              "分母为可判定记录数。fit 为 7401 至 7404，test 为 7405 至 7408。"
              "各起点都按自身首投影推算，本项不作总体显著性检验。", "",
              "|臂|分量|原分组|起点|两后续次数相同|首投影与次数相容|全部时刻相容|",
              "|---|---|---|---:|---:|---:|---:|"]

    def fraction(seq):
        seq = [x for x in seq if x is not None]
        return f"{sum(seq)}/{len(seq)}" if seq else "—"

    parts = ("mean", "shape", "raw")
    for a in two.ARMS:
        for p in parts:
            for split in ("fit", "test"):
                sub = [r for r in rows if (r["arm"], r["part"], r["split"]) == (a, p, split)]
                if not sub:
                    continue
                stable = fraction(r["n1"] == r["n2"] for r in sub if None not in (r["n1"], r["n2"]))
                cells = [a, two.LABELS[p], split, str(len(sub)), stable,
                         fraction(r["count_match"] for r in sub), fraction(r["timing_match"] for r in sub)]
                lines.append("|"+"|".join(cells)+"|")
    lines += ["", "## 逐起点核对", "",
              "两条指单条后续各自的变号次数。均值、模型为平均投影和首步模型的变号次数。"
              "方向外列为第 35 步和第 36 至 48 步平均的方向外相对能量，后者为交叉估计，可为负。"]
    for p in parts:
        lines += ["", "### "+two.LABELS[p], "",
                  "|臂|起点|z|κ₃₅|两条|均值|模型|z 必要区间|次数相容|时刻相容|方向外 35|方向外 36–48|",
                  "|---|---:|---:|---:|---|---:|---:|---|---|---|---:|---:|"]
        for r in rows:
            if r["part"] != p:
                continue
            interval = "—"
            if r["n_mean"] is not None:
                low = "−∞" if r["z_low"] is None else fmt(r["z_low"])
                high = "+∞" if r["z_high"] is None else fmt(r["z_high"])
                interval = f"({low}, {high})"
            cells = [r["arm"], str(r["seed"]), fmt(r["z"]), fmt(r["kappa35"]),
                     fmt(r["n1"])+"/"+fmt(r["n2"]), fmt(r["n_mean"]), fmt(r["n_model"]),
                     interval, flag(r["count_match"]), flag(r["timing_match"]),
                     fmt(r["orth35"]), fmt(r["orth_avg"])]
            lines.append("|"+"|".join(cells)+"|")
    lines += ["", "## 如何读这些数", "",
              "同一标量方向还要求 35 步方向外能量为零，后续的方向外可重复能量在期望上也为零。"
              "首步与次数不相容，只说明确定性预测与本次读数不符。两条重抽不足以可靠估计"
              "条件均值的变号次数。共享的首个后续批本身也可能改变相位。", "",
              "从第 36 步才约束递推的单刚度外推使用真实的两个初值，本检查不直接否定那个预报器。"
              "零方向或接近零的倍率用横线标出未判定值。"
              "[逐时倍率与符号串](modes.csv)中的 z_margin 是到最近端点的有符号距离，"
              "区间内为正。", ""]
    return "\n".join(lines)


def analyze(directory, out, partial=False):
    directory, out = Path(directory), Path(out)
    require(directory.is_dir(), ("missing directory", directory))
    require(out.resolve() != Path(__file__).resolve().parent,
            "use a results directory separate from MODES.md")
    paths = {(a, s): directory/f"conditional-{a}-{s}.json" for a, s in two.PANEL}
    keys = {k for k, f in paths.items() if f.is_file()}
    rows, target = process(keys, lambda a, s: paths[a, s].read_bytes(), partial)
    report = render(rows, target, two.PANEL-keys)
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["arm", "seed", "backend", "part", "split"]
    with (out/"modes.csv").open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out/"modes.md").write_text(report, encoding="utf8", newline="\n")
    return rows



def synthetic(arm, seed, path, orth=0.):
    a = [path[t-34] for _, t in two.ROWS]
    w = [0. if t == 34 else orth for _, t in two.ROWS]
    # Two equally weighted images, each with a mean and an antisymmetric part.
    g = [[(.4*a[i]*a[j]+.2*w[i]*w[j]) for j in range(28)] for i in range(28)]
    common = [[v, -v]+[0.]*8 for v in a]
    return json.dumps(dict(arm=arm, seed=seed, backend="cpu", rows=two.ROWS,
                           gram=g, mean=common, ce=[0.]*28, losses=[[1., 1.]]*28)).encode()


def tests():
    def close(x, y):
        require(math.isclose(x, y, abs_tol=1.e-12, rel_tol=1.e-12), (x, y))

    # Independent closed form of the constant-rho symmetric tridiagonal matrix.
    constant = {t: (1., 1., .9) for t in TIMES}
    for j, root in enumerate(eigenvalues(constant), 1):
        close(root, 1.9-2*math.sqrt(.9)*math.cos(j*math.pi/15))
    require(sturm_count(2., {t: (1., 1., 1.) for t in TIMES}) == 7, "interior zeros")
    require(sign_info([1., 1.e-13, -1.])[1] is None, "zero sign")
    paths = {}
    for arm in two.ARMS:
        factors = schedule(arm)
        eig = eigenvalues(factors)
        p = 1+factors[35][2]
        close(factors[35][2], .9375507266040704 if arm == "W" else .9265685375119904)
        for n in range(15):
            lo, hi, left, right = bounds(n, factors, eig)
            low, high = (0. if lo is None else lo), (eig[-1]+.1 if hi is None else hi)
            k = .37*low+.63*high
            z = p-k
            require((left is None or z > left) and (right is None or z < right), "interval")
            require(sturm_count(k, factors) == n, (arm, k, n))
        path = trajectory(.9*eig[1]+.1*eig[2], factors)
        paths[arm] = path

        def result(z, orth):
            sample = path.copy()
            sample[1] = z
            raw = synthetic(arm, 7401, sample, orth)
            g = two.matrices(json.loads(raw))["shape"]
            return measure(g, 1.e-12, factors, eig)

        exact = result(path[1], .3)
        close(exact["orth35"], .09)
        close(exact["orth_avg"], .09)
        require(exact["timing_match"] == 1, "timing independent of perpendicular response")
        shifted = result(p-(.1*eig[1]+.9*eig[2]), 0.)
        require(shifted["count_match"] == 1 and shifted["timing_match"] == 0,
                "same count but different timing")
        wrong = result(1.35, 0.)
        require(wrong["count_match"] == 0 and wrong["z_margin"] < 0, "wrong first projection")
        require(not measure([[0.]], 1.e-12, factors, eig)["active"], "degenerate projection")
    rows, models = process(two.PANEL, lambda a, s: synthetic(a, s, paths[a]))
    require(len(rows) == 48 and all(r["n_mean"] == 2 and r["timing_match"] for r in rows),
            "synthetic panel")
    require("方向外" in render(rows, models, set()), "missing directional diagnostic")
    one, _ = process({("W", 7406)}, lambda a, s: synthetic(a, s, paths[a]), True)
    require(len(one) == 3, "single start needs no calibration")
    print("Passed 14 analytic roots, all count intervals, sign timing and 48 synthetic rows.")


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
