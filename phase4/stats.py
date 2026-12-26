"""Independent conditional-redraw statistics. Python standard library only.

python -Bm phase4.stats --data phase4/cuda --out phase4/results
python -Bm phase4.stats --test
"""
import argparse
import csv
import functools
import itertools
import json
import math
from pathlib import Path
from statistics import median, stdev


TAU = 1e-5
EPS = 1e-17
SEEDS = tuple(range(6801, 6809))
ARMS = ("W", "R")
METHODS = ("ref", "pool", "all", "end", "full", "corr")
CONTRASTS = (("full", "base"), ("full", "ref"), ("full", "pool"),
             ("full", "all"), ("full", "end"), ("corr", "ref"), ("corr", "all"))
VECTORS = ("q", "e", "h", "a", "delta")
PAIRS = tuple(itertools.combinations(range(4), 2))
DISJOINT = (("12", "34"), ("13", "24"), ("14", "23"))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def mean(seq):
    seq = tuple(seq)
    return math.fsum(seq)/len(seq)


def dot(x, y):
    return math.fsum(a*b for a, b in zip(x, y, strict=True))


def norm(v):
    return math.hypot(*v)


def unit(v):
    n = norm(v)
    require(n > EPS, "zero reference direction")
    return tuple(x/n for x in v)


def difference(v, w):
    return tuple(x-y for x, y in zip(v, w, strict=True))


def average(*vectors):
    return tuple(map(mean, zip(*vectors, strict=True)))


def reject(v, s):
    d = dot(s, v)
    return tuple(x-d*y for x, y in zip(v, s, strict=True))


def vector(v):
    require(len(v) == 14 and all(map(math.isfinite, v)), "invalid 14-vector")
    return tuple(v)


def directions(b, first, second):
    """No access to draws 3 and 4. Use mean gradients even for the fallback check."""
    s = unit(b)
    q, e, h = (average(first[k], second[k]) for k in ("q", "e", "h"))
    correction = reject(difference(q, e), s)
    raw = dict(ref=b, pool=h, all=average(b, first["h"], second["h"]), end=e, full=q,
               corr=tuple(x+y for x, y in zip(b, correction, strict=True)))
    fallback = [k for k, v in raw.items() if norm(v) <= EPS]
    return {k: (s if k in fallback else unit(v)) for k, v in raw.items()}, fallback


def mechanisms(b, draws, r):
    """Compute the six symmetric kernels and their one-seed means. No losses used."""
    require(len(draws) == 4, "expected four draws")
    s, bn = unit(b), norm(b)
    raw = [dict(d, delta=difference(d["q"], d["e"])) for d in draws]
    orth = [{k: reject(d[k], s) for k in VECTORS} for d in raw]
    pairs = {}
    for i, j in PAIRS:
        p = {}
        for prefix, seq in (("raw", raw), ("orth", orth)):
            for a, c in itertools.combinations_with_replacement(VECTORS, 2):
                p[f"{prefix}_{a}_{c}"] = (dot(seq[i][a], seq[j][c])+dot(seq[j][a], seq[i][c]))/2
        p["X"] = r*r*p["raw_q_q"]
        p["Y"] = r*(dot(s, raw[i]["q"])+dot(s, raw[j]["q"]))/2
        for k in VECTORS:
            p["R_"+k] = r*r*p[f"orth_{k}_{k}"]
            p["J_"+k] = (r/bn)*p["orth_q_"+k]
        p["J"] = p.pop("J_delta")
        p["Z"] = p["R_delta"]
        p["D"] = p["R_q"]-2*TAU*p["Y"]-TAU**2
        require(math.isclose(p["J"]+p["J_e"], p["J_q"], rel_tol=1e-10, abs_tol=1e-14),
                "propagation and endpoint terms do not add up")
        pairs[f"{i+1}{j+1}"] = p

    u = {k: mean(p[k] for p in pairs.values()) for k in pairs["12"]}
    # A product of disjoint kernels estimates the squared conditional mean.
    for k in ("D", "J", "Z", "R_delta", "R_q", "X", "Y"):
        square = mean(pairs[i][k]*pairs[j][k] for i, j in DISJOINT)
        u["var_"+k] = u[k]**2-square
    for k in VECTORS:
        u["self_"+k] = r*r*mean(dot(d[k], d[k]) for d in orth)
        u["noise_"+k] = u["self_"+k]-u["R_"+k]
    u["J12"], u["J34"] = pairs["12"]["J"], pairs["34"]["J"]
    u["J_positive"] = int(u["J12"] > 0 and u["J34"] > 0)
    u["J_negative"] = int(u["J12"] < 0 and u["J34"] < 0)
    u["J_agree"] = u["J_positive"]+u["J_negative"]
    u["J_tie"] = int(u["J12"] == 0 or u["J34"] == 0)
    u["J_split_product"] = u["J12"]*u["J34"]
    u["J_always_positive"] = int(u["J34"] > 0)
    u["J_error"] = u["J12"]-u["J34"]
    u["s_dot_q"] = mean(dot(s, d["q"]) for d in raw)
    # Jensen applies to expectations, not to a particular realized quadruple.
    u["U4"] = r*norm(average(*(d["q"] for d in raw)))-u["Y"]
    u["U1"] = r*mean(norm(d["q"]) for d in raw)-u["Y"]
    return u, pairs


def analyze(job):
    """Audit a saved run and return one seed row and the six dependent pair rows."""
    draws, b = job["draws"], vector(job["b"])
    r, alpha = job["r"], job["alpha"]
    require(len(draws) == 4 and math.isfinite(r) and r > EPS and 0 < alpha <= .1,
            "invalid geometry or draw count")
    require(job.get("margin", 0.) >= -1e-14, "infeasible sphere")
    require(all(d.get("i", i) == i for i, d in enumerate(draws)), "draw order mismatch")
    vectors = [{k: vector(d[k]) for k in ("q", "e", "a", "h")} for d in draws]
    action, fallback = directions(b, *vectors[:2])
    if "unit" in job:
        require(set(job["unit"]) == set(action), "incomplete action set")
        for k in METHODS:
            require(math.dist(action[k], vector(job["unit"][k])) < 1e-9, f"action mismatch: {k}")
    if "fallback" in job:
        require(sorted(job["fallback"]) == sorted(fallback), "fallback mismatch")
    if "lock_order" in job:
        require(job["lock_order"] == [d["ids"] for d in draws[:2]], "incorrect preview records")
    if all("ids" in d for d in draws):
        require(len({d["ids"] for d in draws}) == 4, "duplicated redraw")
    u, pairs = mechanisms(b, vectors, r)
    if "predicted_J" in job:
        require(math.isclose(job["predicted_J"], u["J12"], rel_tol=1e-9, abs_tol=1e-14),
                "locked J does not match draws 1 and 2")
    tag = dict(backend=job["backend"], arm=job["arm"], seed=job["seed"])
    row = dict(**tag, alpha=alpha, r=r, b_norm=norm(b), fallback=" ".join(fallback), **u)
    if "reserve_seconds" in job:
        # Reuse timing segments. End gradients are already included in the full sweep.
        ref = job["reserve_seconds"]
        pool, end, full = (math.fsum(d[k+"_seconds"] for d in draws[:2])
                           for k in ("static", "end", "full"))
        require(0 < ref and 0 < pool and 0 < end <= full, "invalid timing")
        row.update(sec_base=0., sec_ref=ref, sec_pool=pool, sec_all=pool+ref, sec_end=end,
                   sec_full=full, sec_corr=full+ref)
    for d in draws[2:]:
        loss = d["losses"]
        require(set(loss) == {"base", *METHODS} and
                all(math.isfinite(x) and x >= 0 for x in loss.values()), "invalid held-out CE")
        if "base" in d:
            require(d["base"] == loss["base"], "baseline mismatch")
        if "parts" in d:
            for k in loss:
                require(len(d["parts"][k]) == 2 and abs(mean(d["parts"][k])-loss[k]) < 1e-12,
                        f"incorrect probe mean: {k}")
    for k in ("base", *METHODS):
        row["ce_"+k] = mean(d["losses"][k] for d in draws[2:])
    for a, c in CONTRASTS:
        key = a+"_"+c
        obs = [d["losses"][c]-d["losses"][a] for d in draws[2:]]
        row["diff_"+key] = mean(obs)
        row["test3_"+key], row["test4_"+key] = obs
        row["valid_"+key] = int(a not in fallback and c not in fallback)
        # Versus the unmodified step, the common circle recentering does not cancel.
        if c != "base":
            du = difference(action[a], action[c])
            pred = [r*dot(d["q"], du) for d in vectors[2:]]
            row["linear_"+key] = mean(pred)
            row["resid_"+key] = mean(obs)-mean(pred)
            row["mae_"+key] = mean(abs(x-y) for x, y in zip(pred, obs, strict=True))
    require(all(math.isfinite(x) for x in row.values() if isinstance(x, float)), "nonfinite statistics")
    return row, [dict(**tag, pair=ij, **p) for ij, p in pairs.items()]


@functools.cache
def resamples(n):
    """All n^n resamples of n seed rows, grouped by their exact multiplicities."""
    require(1 <= n <= 8, "unexpected sample size")

    def allocate(left, size):
        if size == 1:
            yield (left,), 1
            return
        for k in range(left+1):
            for tail, weight in allocate(left-k, size-1):
                yield (k, *tail), weight*math.comb(left, k)

    cases = tuple(allocate(n, n))
    require(sum(w for _, w in cases) == n**n, "resampling weights")
    return cases


def interval(values):
    """Inverse empirical CDF of the seed-mean bootstrap at .025 and .975."""
    n = len(values)
    if n < 2:
        return None, None
    if min(values) == max(values):
        return values[0], values[0]
    ranked = sorted((dot(counts, values)/n, w) for counts, w in resamples(n))
    lo, cumulative = None, 0
    for x, weight in ranked:
        cumulative += weight
        if lo is None and cumulative*40 >= n**n:
            lo = x
        if cumulative*40 >= 39*n**n:
            return lo, x
    raise ArithmeticError("bootstrap quantile")


def sign_p(values, against=0.):
    greater = sum(x > against for x in values)
    smaller = sum(x < against for x in values)
    n = greater+smaller
    tails = sum(math.comb(n, i) for i in range(min(greater, smaller)+1))
    return min(1., 2*tails/2**n)


def summary(values):
    n = len(values)
    low, high = interval(values)
    loo = [mean(values[:i]+values[i+1:]) for i in range(n)] if n > 1 else []
    return dict(n=n, mean=mean(values), median=median(values), sd=stdev(values) if n > 1 else None,
                wins=sum(x > 0 for x in values), ties=sum(x == 0 for x in values),
                losses=sum(x < 0 for x in values), sign_p=sign_p(values),
                q025=low, q975=high, loo_min=min(loo, default=None), loo_max=max(loo, default=None))


def bounds(rows):
    """The equal-start envelope is a function of two population moments."""
    x, y = ([row[k] for row in rows] for k in ("X", "Y"))
    mx, my = mean(x), mean(y)
    result = dict(X=mx, Y=my, plug_in=math.sqrt(mx)-my if mx >= 0 else None,
                  U4=mean(row["U4"] for row in rows), U1=mean(row["U1"] for row in rows),
                  upper_X=None, lower_Y=None, upper_joint=None)
    if len(rows) == 8:
        # Two one-sided 97.5% Student limits, t_(.975,7). No independence of X,Y assumed.
        c = 2.3646242515927844/math.sqrt(8)
        upper_x, lower_y = mx+c*stdev(x), my-c*stdev(y)
        candidate = math.sqrt(upper_x)-lower_y if upper_x >= 0 else None
        result.update(upper_X=upper_x, lower_Y=lower_y,
                      upper_joint=candidate if candidate is not None and candidate >= 0 else None)
    return result


def gate(complete, passed):
    return ("pass" if passed else "fail") if complete else "pending"


def summarize(rows, complete):
    """All inferential and screening summaries use one row per seed."""
    tag = dict(backend=rows[0]["backend"], arm=rows[0]["arm"])
    require(not complete or len(rows) == 8, "screen requires eight starts")

    def values(k):
        return [row[k] for row in rows]

    def med_seconds(method):
        k = "sec_"+method
        return median(values(k)) if all(k in row for row in rows) else None

    mechanisms_table, paired = [], []
    for k in ("Z", "J", "D", "R_q", "J12", "J34", "J_q", "J_e", "J_a", "J_h",
              "noise_delta", "noise_q", "X", "Y", "U4", "U1"):
        stats = summary(values(k))
        squared = k in ("Z", "D", "R_q", "noise_delta", "noise_q", "X")
        screen = gate(complete, stats["mean"] > 0 and stats["wins"] >= 7) if k in ("Z", "J") else "na"
        mechanisms_table.append(dict(**tag, metric=k, power=2 if squared else 1, **stats,
                                     mean_cond_var=mean(values("var_"+k)) if "var_"+k in rows[0] else None,
                                     screen=screen))
    for method, control in CONTRASTS:
        key = method+"_"+control
        vals = values("diff_"+key)
        stats = summary(vals)
        valid = all(values("valid_"+key))
        # The minimum effect applies to the mean. Count individual wins at zero.
        if method == "full":
            target = TAU if control in ("pool", "all", "end") else 0.
            screen = gate(complete, valid and stats["mean"] > target and stats["wins"] >= 7)
        else:
            screen, target = "secondary", None
        forecast = control != "base"
        paired.append(dict(**tag, method=method, control=control, **stats, threshold=target,
                           screen=screen, valid=int(valid), wins_above_tau=sum(v > TAU for v in vals),
                           sign_p_tau=sign_p(vals, TAU),
                           fail_seeds=" ".join(str(row["seed"]) for row, v in zip(rows, vals, strict=True)
                                               if v <= 0),
                           both_test_wins=sum(row["test3_"+key] > 0 and row["test4_"+key] > 0 for row in rows),
                           linear=mean(values("linear_"+key)) if forecast else None,
                           residual=mean(values("resid_"+key)) if forecast else None,
                           mae=mean(values("mae_"+key)) if forecast else None,
                           med_sec_method=med_seconds(method), med_sec_control=med_seconds(control)))

    hit = sum(values("J_agree"))
    constant = sum(values("J_always_positive"))
    arm_summary = dict(**tag, n=len(rows), **bounds(rows), J_hits=hit, J_const_hits=constant,
                       J_pp=sum(values("J_positive")), J_nn=sum(values("J_negative")),
                       J_ties=sum(values("J_tie")), J_bias=mean(values("J_error")),
                       J_mae=mean(map(abs, values("J_error"))),
                       J_rmse=math.sqrt(mean(x*x for x in values("J_error"))),
                       J_repeat=gate(complete, hit >= 7),
                       J_above_constant=gate(complete, hit > constant),
                       mechanism=gate(complete, all(t["screen"] == "pass" for t in mechanisms_table
                                                    if t["metric"] in ("Z", "J"))),
                       full=gate(complete, all(t["screen"] == "pass" for t in paired if t["method"] == "full")))
    return mechanisms_table, paired, arm_summary


def read_panel(directory, partial=False):
    rows, kernels, missing = [], [], []
    for arm, seed in itertools.product(ARMS, SEEDS):
        path = directory/f"conditional-{arm}-{seed}.json"
        try:
            job = json.loads(path.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            if not partial:
                raise
            missing.append(f"{arm}{seed}")
            continue
        require((job["arm"], job["seed"]) == (arm, seed), f"{path}: file identity mismatch")
        draws = job.get("draws", [])
        if partial and (len(draws) < 4 or any("losses" not in d for d in draws[2:])):
            missing.append(f"{arm}{seed}")
            continue
        try:
            row, pairs = analyze(job)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        rows.append(row)
        kernels.extend(pairs)
    require(len({r["backend"] for r in rows}) <= 1, "cannot pool different backends")
    return rows, kernels, missing


def save_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ["backend", "arm"]
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".14g") if isinstance(v, float) else v for k, v in row.items()})


def markdown(rows, missing, mechanisms_table, paired, groups):
    def fmt(x, power=1):
        return "—" if x is None else f"{x*1e6**power:+.3f}"

    def band(a, b, power=1):
        return "—" if a is None else f"[{fmt(a,power)}, {fmt(b,power)}]"

    labels = {"pending": "未齐", "secondary": "次要", "na": "—", "fail": "未通过", "pass": "通过"}
    lines = ["# 第四阶段独立统计复算", ""]
    if missing:
        lines += ["**记录未齐，仅供核对进度。** 缺少或未完成的任务为 "+"、".join(missing)+"。", ""]
    if not rows:
        return "\n".join(lines)
    lines += [f"计算平台为 {rows[0]['backend']}，共 {len(rows)}/16 个优化器与初始化组合。"
              "每个初始化只计一次，四次重抽的六个组合共享数据。各次交叉熵先按图片平均，再等权平均两次评价。",
              "", "交叉熵和一阶量以每图 10⁻⁶ 自然对数单位表示，平方量按 10⁻¹² 缩放。"
              "区间为按初始化重抽的双侧 95% 均值自助百分位区间。双侧符号检验剔除平局。小样本下只作描述。",
              "", "full 对 pool、all、end 要求平均改善严格超过 10，对 base、ref 要求平均改善严格为正。"
              "每项均需至少 7 个起点改善。corr 单列。任何使用回退方向的比较都不能通过。", ""]
    for g in groups:
        arm, n = g["arm"], g["n"]
        data = [r for r in rows if r["arm"] == arm]
        table = [t for t in paired if t["arm"] == arm]
        title = "预热 AdamW" if arm == "W" else "RAdam"
        lines += [f"## {title}（{n} 个初始化）", "",
                  f"正交响应与有符号传播筛查{labels[g['mechanism']]}，符号重复筛查{labels[g['J_repeat']]}，"
                  f"full 五项有限干预筛查{labels[g['full']]}。", "",
                  "### 方向的可重复性", "",
                  "|量|均值|中位数|均值区间|严格为正|双侧 p|筛查|",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for t in mechanisms_table:
            if t["arm"] != arm or t["metric"] not in ("Z", "J", "D", "R_q", "J_e", "J_q", "J_h"):
                continue
            power = t["power"]
            label = t["metric"]+(" (10⁻¹²)" if power == 2 else "")
            lines.append(f"|{label}|{fmt(t['mean'],power)}|{fmt(t['median'],power)}|"
                         f"{band(t['q025'],t['q975'],power)}|{t['wins']}/{n}|{t['sign_p']:.4g}|{labels[t['screen']]}|")
        lines += ["", "Z 衡量正交传播的可重复能量，J 衡量微小传播修正的有符号导数。"
                  "J_e 与 J 相加得到 J_q，J_h 来自同批静态梯度。R_q 是完整响应的正交交叉量。"
                  "D 使用完整响应，跨起点平均含隐式权重。", "",
                  f"用 J₁₂ 预报 J₃₄ 的符号，共 {g['J_hits']}/{n} 次同号，其中同正 {g['J_pp']} 次、"
                  f"同负 {g['J_nn']} 次，至少一项为零有 {g['J_ties']} 次。"
                  f"恒猜正命中 {g['J_const_hits']}/{n} 次。预测减实测的平均值为 {fmt(g['J_bias'])}，"
                  f"平均绝对误差为 {fmt(g['J_mae'])}，均方根误差为 {fmt(g['J_rmse'])}。", ""]
        if g["J_hits"] <= g["J_const_hits"]:
            lines += ["符号命中数未超过恒猜正，无法据此声称能辨别起点间差异。", ""]
        lines += ["### 相对静态参考的理想一阶余量", "",
                  f"等权矩上界的代入值为 {fmt(g['plug_in'])}。联合单侧近似上限为 {fmt(g['upper_joint'])}。"
                  f"由四次均值和单次范数得到的两种 Jensen 上界估计分别为 {fmt(g['U4'])} 和 {fmt(g['U1'])}。",
                  "", "联合上限只对八个起点计算，使用 X 的单侧 97.5% 上限和 Y 的单侧 97.5% 下限，依赖小样本 t 近似。"
                  "根号内数值为负或上限与非负余量矛盾时留空。代入值和 Jensen 估计均不能用作置信上限。", "",
                  "### 两次独立评价的实际损失差", "",
                  "对照减候选为正表示候选改善。剔一列列出每次移除一个初始化后均值的最小值和最大值。", "",
                  "|候选 / 对照|均值|中位数|胜 / 平 / 负|均值区间|双侧 p|剔一范围|筛查|",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for t in table:
            lines.append(f"|{t['method']} / {t['control']}|{fmt(t['mean'])}|{fmt(t['median'])}|"
                         f"{t['wins']} / {t['ties']} / {t['losses']}|{band(t['q025'],t['q975'])}|"
                         f"{t['sign_p']:.4g}|{band(t['loo_min'],t['loo_max'])}|{labels[t['screen']]}|")
        lines += ["", "### 一阶预测与有限干预", "",
                  "下表只使用第 3、4 次评价的后验梯度。base 缺少公共回缩项，故只列其真实差。", "",
                  "|候选 / 对照|一阶均值|实测均值|平均残差|平均绝对误差|两次都胜|",
                  "|---|---:|---:|---:|---:|---:|"]
        for t in table:
            lines.append(f"|{t['method']} / {t['control']}|{fmt(t['linear'])}|{fmt(t['mean'])}|"
                         f"{fmt(t['residual'])}|{fmt(t['mae'])}|{t['both_test_wins']}/{n}|")
        lines += [""]
        if all("sec_full" in row for row in data):
            times = "、".join(f"{k} {median(row['sec_'+k] for row in data):.2f}" for k in METHODS)
            lines += [f"选向计时片段合计的中位数（秒）为 {times}。"
                      "预留静态梯度计时含批次构造、增强和使用 CUDA 时的数据搬运。四次重抽均在计时前备好批次。"
                      "end 还含为反扫保存轨迹和计算仅含显式衰减的 edecay 投影。"
                      "各项复用共享计算片段，未单独测量各方法的部署耗时。", ""]
        failures = [f"{t['seed']} ({t['fallback']})" for t in data if t["fallback"]]
        note = "使用静态回退的起点和方法为 "+"、".join(failures)+"。" if failures else "没有方法使用静态回退。"
        lines += [note, ""]
    return "\n".join(lines)


def process(directory: Path, out: Path, partial=False):
    """Write only stats* files. Never complete a panel from a different backend."""
    rows, pairs, missing = read_panel(directory, partial)
    mechanisms_table, paired, groups = [], [], []
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        if group:
            metrics, contrasts, aggregate = summarize(group, not missing)
            mechanisms_table.extend(metrics)
            paired.extend(contrasts)
            groups.append(aggregate)
    text = markdown(rows, missing, mechanisms_table, paired, groups)
    out.mkdir(parents=True, exist_ok=True)
    for filename, table in (("stats.csv", rows), ("stats-kernels.csv", pairs),
                            ("stats-mechanism.csv", mechanisms_table), ("stats-paired.csv", paired),
                            ("stats-bounds.csv", groups)):
        save_csv(out/filename, table)
    (out/"stats.md").write_text(text, encoding="utf8", newline="\n")
    print("Stats:", len(rows), "seed/optimizer records,", len(pairs), "dependent kernels")
    for g in groups:
        print(g["arm"], "Z/J", g["mechanism"], "sign hits", g["J_hits"], "/", g["n"],
              "always positive", g["J_const_hits"], "full", g["full"])
    return rows


def tests():
    """Deterministic tests with no model, files, backend or data dependencies."""
    def two(x, y):
        return (x, y)+(0.,)*12

    def check(x, y):
        require(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-17), (x, y))

    b, r = two(2., 0.), .25
    fixed = dict(q=two(2., 3.), e=two(2., 1.), h=b, a=b)
    u, pairs = mechanisms(b, [fixed]*4, r)
    require(len(pairs) == 6, "pair count")
    check(u["J"], .75)
    check(u["R_delta"], .25)
    check(u["D"], .5625-TAU-TAU**2)
    check(u["U4"], r*(math.sqrt(13)-2))
    check(u["var_D"], 0.)
    check(bounds([u]*8)["upper_joint"], u["U4"])
    opposite = dict(fixed, q=two(-1., 0.))
    negative, _ = mechanisms(b, [opposite]*4, r)
    check(negative["R_q"], 0.)
    check(negative["D"], 2*r*TAU-TAU**2)

    # Pure noise in the residual coordinate. The six dependent products have a
    # zero mean. The disjoint-product estimator targets the variance of the U mean.
    outcomes = []
    for signs in itertools.product((-1., 1.), repeat=4):
        draws = [dict(fixed, q=two(2., z), e=b) for z in signs]
        outcomes.append(mechanisms(b, draws, r)[0])
    check(mean(o["R_delta"] for o in outcomes), 0.)
    check(mean(o["noise_delta"] for o in outcomes), r*r)
    check(mean(o["var_R_delta"] for o in outcomes), r**4/6)
    check(mean(o["J_agree"] for o in outcomes), .5)
    require(min(o["R_delta"] for o in outcomes) < 0, "cross-products were clipped")
    for k in ("D", "J", "R_delta"):
        center = mean(o[k] for o in outcomes)
        check(mean(o["var_"+k] for o in outcomes), mean((o[k]-center)**2 for o in outcomes))

    # Nonzero conditional mean with correlated parallel and orthogonal noise.
    # Verify the linear and degenerate quadratic terms of Var(D) independently.
    cases = []
    for signs in itertools.product((-1., 1.), repeat=4):
        draws = [dict(fixed, q=two(1.+z, 2.+z)) for z in signs]
        cases.append(mechanisms(b, draws, r)[0])
    check(mean(o["D"] for o in cases), 4*r*r-2*r*TAU-TAU**2)
    check(mean(o["var_D"] for o in cases), (2*r*r-r*TAU)**2+r**4/6)

    # The held-out draws change the target, never the locked forecast.
    losses = {k: 2. for k in ("base", *METHODS)}
    test3 = dict(fixed, losses=dict(losses, full=1.75))
    test4 = dict(fixed, losses=dict(losses, full=2.125))
    job = dict(seed=6801, arm="W", backend="cpu", alpha=.1, b=b, r=r,
               draws=[fixed, fixed, test3, test4], predicted_J=.75)
    row, _ = analyze(job)
    check(row["diff_full_ref"], .0625)
    check(row["linear_full_ref"], r*(math.sqrt(13)-2))
    job["draws"][3] = dict(test4, q=two(-2., -3.))
    other, _ = analyze(job)
    check(other["J12"], row["J12"])
    check(other["linear_full_ref"], 0.)
    _, fallback = directions(b, fixed, dict(fixed, q=two(-2., -3.)))
    require(fallback == ["full"], "zero-action fallback")

    # Seven positive signs suffice only if the *mean* also clears the target.
    group = [dict(row, seed=i, diff_full_pool=TAU) for i in SEEDS]
    require(summarize(group, True)[2]["full"] == "fail", "mean exactly at target")
    group[0]["diff_full_pool"] = -TAU
    group[1]["diff_full_pool"] = 4*TAU
    require(summarize(group, True)[2]["full"] == "pass", "seven positive signs")
    require(summarize(group, False)[2]["full"] == "pending", "incomplete panel")
    group[0]["valid_full_pool"] = 0
    require(summarize(group, True)[2]["full"] == "fail", "fallback arm passed")

    require(len(resamples(8)) == 6435, "multiplicity classes")
    require(interval([0.]*4+[1.]*4) == (.125, .875), "Binomial bootstrap quantiles")
    check(sign_p([0.]*8), 1.)
    check(sign_p([1.]*7+[-1.]), .0703125)
    check(sign_p([1.]*7+[0.]), .015625)
    check(summary([1., 3., 8.])["loo_min"], 2.)
    require(bounds([dict(X=-1., Y=0., U4=1., U1=2.)]*8)["upper_joint"] is None,
            "invalid square root was clipped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--test", "--self-test", action="store_true")
    args = parser.parse_args()
    if args.test:
        tests()
        print("Conditional statistics tests passed.")
    if args.data is not None and args.out is not None:
        process(args.data, args.out, args.partial)
    elif not args.test or args.data is not None or args.out is not None:
        parser.error("supply both --data and --out, or --test")
