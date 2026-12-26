"""Post-hoc projection of the crossed-state history response. See Q_PROJECTION.md."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from . import intervention as iv

SEEDS = range(7301, 7309)
TIMES = (35, 38, 48)
PANEL = {(a, s) for a in "WR" for s in SEEDS}
NAMES = {"one": "一步自由", "free": "同刻自由", "motion": "位移重建"}
DIRECTIONS = {"one": (1, "one"), "free": (3, "Q"), "motion": (11, "move_Q")}
METRICS = ("M_Q", "parallel", "orthogonal", "B", "C", "H", "R", "coefficient_gap",
           "B_Q", "residual_Q", "gain_Q", "cos_Q")
RATIOS = ("parallel_fraction", "amplitude", "relative_motion_error")
FIELDS = ("arm", "scope", "seed", "step", "direction", "n", *METRICS, *RATIOS)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def directions(t):
    return ("one", "free", "motion") if t == 48 else ("one", "free")


def project(g, t):
    """One readout. Always cross suffixes before averaging readouts or starts."""
    ref = iv.moment(g, t)
    rows = {}
    for name in directions(t):
        k, tag = DIRECTIONS[name]
        norm2, a, b = g[k][k], g[k][5], g[k][7]
        require(norm2 >= 0., "negative predictor norm")
        along = a*b/(2*norm2) if norm2 else 0.
        M = g[5][7]/2
        B, C = norm2/2, (a+b)/4
        H = 2*C-B
        orthogonal = M-along
        gap = along-H
        # Residual cross-products use the same two suffixes as the target.
        residual = (a-norm2)*(b-norm2)/(2*norm2) if norm2 else 0.
        tol = 1.e-11*max(abs(M), abs(B), abs(C), abs(along), 1.e-18)
        for x, y in ((M, ref["M_Q"]), (B, ref["B_"+tag]), (C, ref["C_"+tag]),
                     (H, ref["H_"+tag]), (gap, residual), (orthogonal+gap, ref["R_"+tag])):
            require(abs(x-y) <= tol, (name, "projection identity", x, y))
        row = dict(M_Q=M, parallel=along, orthogonal=orthogonal, B=B, C=C, H=H,
                   R=M-H, coefficient_gap=gap, B_Q=ref["B_Q"])
        if t == 48:
            row.update({k: ref[k] for k in ("residual_Q", "gain_Q", "cos_Q")})
        require(all(math.isfinite(v) for v in row.values()), "nonfinite projection")
        rows[name] = row
    return rows


def reduce_values(rows):
    return {k: mean(r[k] for r in rows) for k in METRICS if k in rows[0]}


def seed_rows(job):
    rows = []
    for t in TIMES:
        grams = job["parts"][str(t)]["gram"]
        require(len(grams) == 2, "need both readouts")
        samples = [project(g, t) for g in grams]
        for name in directions(t):
            result = reduce_values([z[name] for z in samples])
            rows.append(dict(arm=job["arm"], scope="seed", seed=job["seed"], step=t,
                             direction=name, n=1, **result))
    return rows


def average(rows):
    require(len({(r["arm"], r["step"], r["direction"]) for r in rows}) == 1,
            "do not combine arms, horizons or directions")
    data = reduce_values(rows)
    M = data["M_Q"]
    data["parallel_fraction"] = data["parallel"]/M if M > 0 else None
    data["amplitude"] = math.sqrt(data["B"]/M) if M > 0 else None
    if "residual_Q" in data:
        data["relative_motion_error"] = (math.sqrt(data["residual_Q"]/data["B_Q"])
                                         if data["B_Q"] > 0 else None)
    return dict(arm=rows[0]["arm"], scope="arm", seed=None, step=rows[0]["step"],
                direction=rows[0]["direction"], n=len(rows), **data)


def summaries(rows):
    pooled = []
    for arm in "WR":
        for t in TIMES:
            for name in directions(t):
                selected = [r for r in rows if (r["arm"], r["step"], r["direction"]) == (arm, t, name)]
                if selected:
                    pooled.append(average(selected))
    return pooled


def fmt(x, spec=".6g"):
    return "—" if x is None else format(x, spec)


def render(pooled, missing):
    lines = ["# 改变自由响应的倍率，能解释多少历史效应", "",
             f"已核对 {16-len(missing)}/16 份状态干预记录。这是看过部分结果后的追加分解。"
             "每个读出先投影，再平均两份读出，最后按起点等权。比例均从起点均值计算。", ""]
    if missing:
        lines += ["**尚未收齐。** 缺少 " + "、".join(f"{a}-{s}" for a, s in sorted(missing))+"。", ""]
    if not pooled:
        return "\n".join(lines+["尚无可核对的记录。", ""])
    lines += ["## 可重复历史效应在预报方向内外的分配", "",
              "M 为两条独立后续的历史效应半内积。方向内是允许每个起点和每套读出单独取理想倍率时，"
              "可解释半平方量的交叉估计。方向外为差额。一步自由用第 35 步的预报，同刻自由用该行目标时刻。"
              "位移重建只在第 48 步记录。", "",
              "|臂|步|起点|方向|M|方向内|方向外|方向内占比|",
              "|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in pooled:
        cols = [r["arm"], str(r["step"]), str(r["n"]), NAMES[r["direction"]]]
        cols += [fmt(r[k]) for k in ("M_Q", "parallel", "orthogonal")]
        lines.append("|"+"|".join(cols+[fmt(r["parallel_fraction"], ".3%")])+"|")
    lines += ["", "## 预报幅度与原倍率的得失", "",
              "B 为预报半平方，C 为预报与真实历史效应的带符号半内积，H 为相对零预测的半平方风险降低。"
              "幅度比为 √(平均 B / 平均 M)。倍率差额为方向内估计减 H。", "",
              "|臂|步|方向|B|C|幅度比|H|倍率差额|", "|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in pooled:
        cols = [r["arm"], str(r["step"]), NAMES[r["direction"]]]
        cols += [fmt(r[k]) for k in ("B", "C", "amplitude", "H", "coefficient_gap")]
        lines.append("|"+"|".join(cols)+"|")
    lines += ["", "## 第 48 步用完整参数位移重建自由响应", "",
              "|臂|起点|自由半平方|重建误差半平方|相对均方根误差|平均余弦|读取矩的 H 增益|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in pooled:
        if r["step"] == 48 and r["direction"] == "free":
            cols = [r["arm"], str(r["n"])]
            cols += [fmt(r[k]) for k in ("B_Q", "residual_Q", "relative_motion_error")]
            lines.append("|"+"|".join(cols+[fmt(r["cos_Q"], ".13f"), fmt(r["gain_Q"])])+"|")
    lines += ["", "重建误差只衡量两种事前预报彼此接近的程度。预测真实后续的好坏由 H 判断。"
              "交叉估计可为负，方向内占比也可能超出 0 至 100%。平均 M 不正时省略相关比值。"
              "小样本比例只作描述，不能当作独立机制的贡献率。", "",
              "[分起点数值与汇总](q_projection.csv)中 scope 为 seed 或 arm。第 35 步两种自由方向相同，"
              "不增加重复次数。", ""]
    return "\n".join(lines)


def analyze(directory, out, partial=False):
    directory, out = Path(directory), Path(out)
    require(directory.is_dir(), f"missing directory {directory}")
    require(out.resolve() != Path(__file__).resolve().parent,
            "use a separate output directory to protect Q_PROJECTION.md")
    seen, rows = set(), []
    for path in sorted(directory.glob("state-*.json")):
        job = json.loads(path.read_bytes())
        a, s = job["arm"], job["seed"]
        require(type(s) is int and (a, s) in PANEL and (a, s) not in seen and
                path.name == f"state-{a}-{s}.json" and job["backend"] == "cpu"
                and job["smoke"] is False, path.name)
        seen.add((a, s))
        rows.extend(seed_rows(job))
    require(partial or seen == PANEL, ("missing state panel", sorted(PANEL-seen)))
    pooled = summaries(rows)
    report = render(pooled, PANEL-seen)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"q_projection.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows+pooled)
    (out/"q_projection.md").write_text(report, encoding="utf8", newline="\n")
    return rows, pooled


def tests():
    def close(a, b):
        require(math.isclose(a, b, abs_tol=1.e-12, rel_tol=1.e-11), (a, b))

    def bank(t, one, left=3., right=3.):
        v = [[0.]*4 for _ in range(12 if t == 48 else 10)]
        v[1], v[3] = one, one if t == 35 else [0., 2., 0., 0.]
        v[5], v[7] = [left, 4., 5., 0.], [right, 4., -1., 0.]
        if t == 48:
            v[11] = [0., 2., 0., .2]
        return [[math.fsum(i*j for i, j in zip(x, y, strict=True)) for y in v] for x in v]

    x, y = [1., 0., 0., 0.], [0., 1., 0., 0.]
    rows = project(bank(48, x), 48)
    for key, expected in (("M_Q", 10.), ("parallel", 4.5), ("orthogonal", 5.5),
                          ("H", 2.5), ("coefficient_gap", 2.)):
        close(rows["one"][key], expected)
    close(rows["free"]["parallel"], 8.)
    close(rows["free"]["H"], 6.)
    close(rows["motion"]["H"], 5.98)
    close(rows["motion"]["gain_Q"], .02)
    close(project(bank(38, x, -1., 1.), 38)["one"]["parallel"], -.5)
    close(project(bank(38, [0.]*4), 38)["one"]["parallel"], 0.)
    job = dict(arm="W", seed=7301, parts={str(t): dict(gram=[bank(t, x), bank(t, y)]) for t in TIMES})
    seed = seed_rows(job)
    require(len(seed) == 7, "wrong number of horizons and directions")
    pooled = summaries(seed)
    require(len(pooled) == 7, "wrong number of aggregates")
    one, free, motion = pooled[-3:]
    close(one["parallel"], 6.25)
    close(one["parallel_fraction"], .625)
    close(free["amplitude"], math.sqrt(.2))
    close(motion["relative_motion_error"], .1)
    other = dict(seed[-3], M_Q=2., parallel=-1., seed=7302)
    close(average([seed[-3], other])["parallel_fraction"], 5.25/12)
    require(average([dict(other, M_Q=-1.)])["amplitude"] is None, "invalid denominator")
    require("位移重建" in render(pooled, PANEL-{("W", 7301)}), "missing diagnostic")
    print("Projected two distinct synthetic readouts, including zero and signed projections.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", "--self-test", action="store_true")
    p.add_argument("--data", type=Path, default=Path("phase5/state"))
    p.add_argument("--out", type=Path, default=Path("phase5/diagnostic"))
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    if args.test:
        tests()
        return
    rows, pooled = analyze(args.data, args.out, args.partial)
    print(f"Verified {len(rows)//7}/16 state records and {len(pooled)} pooled projections.")


if __name__ == "__main__":
    main()
