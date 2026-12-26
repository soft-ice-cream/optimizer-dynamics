"""Seed-level finite-memory checks using only the Python standard library.

python -Bm phase5.statistical --test
python -Bm phase5.statistical --data phase5/cpu --out phase5/recheck
"""
import argparse
import csv
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path
from statistics import median, stdev


ARMS = ("W", "R")
STEPS = (34, 38, 48)
SEEDS = {"fit": tuple(range(7101, 7109)), "test": tuple(range(7201, 7209))}
SPLIT = {i: part for part, indices in SEEDS.items() for i in indices}
PANEL = {(arm, seed) for arm in ARMS for seed in SPLIT}
TAU = 1e-5
FRACTION = 0.1
METHODS = ("zero", "raw", "X", "Z", "grad", "move", "brier")
CONTROLS = ("Z_grad", "Z_move", "Z_brier")
MEMORY = ("A", "M", "AM", "BD", "BSD", "total", "M_margin", "M_fraction")
GAINS = ("G", "H", "G_margin", "X0", *CONTROLS, "raw0", "Z_raw")
RISKS = tuple("R_" + k for k in METHODS)
CHOICES = tuple("choice_" + k for k in (*METHODS, "G"))
SCORES = MEMORY + GAINS + RISKS + CHOICES
ID = ("backend", "arm", "seed", "split", "step")
GROUP_FIELDS = (*ID, "i", "delta_bar", "s", "d", "sd", *SCORES)
SEED_FIELDS = (*ID, *SCORES, *("half_" + x for x in SCORES))
SUMMARY_FIELDS = ("backend", "arm", "scope", "step", "metric", "power", "n", "mean",
                  "median", "sd", "se", "t_low", "t_high", "se_fixed",
                  "between_var", "wins", "ties", "losses", "sign_p", "rate_low",
                  "rate_high", "loo_min", "loo_max", "threshold", "min_wins", "screen")
# Two-sided 95% t interval. Index is the number of degrees of freedom.
T975 = (None, 12.706204736, 4.302652730, 3.182446305, 2.776445105, 2.570581836,
        2.446911851, 2.364624252, 2.306004135, 2.262157163, 2.228138852,
        2.200985160, 2.178812830, 2.160368656, 2.144786688, 2.131449546)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def mean(xs):
    xs = tuple(xs)
    return math.fsum(xs) / len(xs)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def measure(delta, pred=None):
    """One group. Suffix-major row order, then independent readout columns."""
    require(isinstance(delta, (tuple, list)) and len(delta) == 4
            and all(map(number, delta)), "four finite contrasts required")
    a, b, c, d = delta
    m = mean(delta)
    u = mean((a, b, -c, -d))
    v = mean((a, -b, c, -d))
    w = mean((a, -b, -c, d))
    # The four Hadamard coordinates are independent algebra checks, not iid data.
    rm = math.fsum((-u*u, -v*v, w*w)) / 2
    M = math.fsum((m*m / 2, rm))
    A = math.fsum((m*m, u*u, -v*v, -w*w)) / 2
    result = dict(delta_bar=m, s=u, d=v, sd=w, A=A, M=M, AM=u*u-w*w,
                  BD=v*v-w*w, BSD=2*w*w, total=mean(x*x for x in delta)/2,
                  M_margin=M-TAU**2, M_fraction=M-FRACTION*A)
    result.update(dict.fromkeys(GAINS + RISKS + CHOICES))

    def check(x, y, scale):
        require(math.isfinite(x) and abs(x-y) <= 128*math.ulp(scale),
                ("inconsistent crossed calculation", x, y))

    scale = result["total"]
    check(A, (a*b + c*d)/4, scale)
    check(M, (a*d + b*c)/4, scale)
    check(math.fsum(result[k] for k in ("M", "AM", "BD", "BSD")), scale, scale)
    if pred is not None:
        require(isinstance(pred, dict) and all(number(pred.get(k)) for k in METHODS)
                and pred["zero"] == 0, "missing or invalid frozen predictions")
        for k in METHODS:
            z = pred[k]
            loss = math.fsum(((m-z)*(m-z) / 2, rm))
            check(loss, ((a-z)*(d-z) + (b-z)*(c-z))/4, max(scale, z*z))
            result["R_"+k] = loss
            result["choice_"+k] = ((z > 0)-(z < 0))*m/2

        def gain(new, old):
            x, y = pred[new], pred[old]
            change = (x-y)*(m-(x+y)/2)
            check(change, result["R_"+old]-result["R_"+new], max(scale, x*x, y*y))
            return change

        result.update(G=gain("Z", "X"), H=gain("Z", "zero"), X0=gain("X", "zero"),
                      raw0=gain("raw", "zero"), Z_raw=gain("Z", "raw"))
        for k in ("grad", "move", "brier"):
            result["Z_"+k] = gain("Z", k)
        result["G_margin"] = result["G"] - FRACTION*M
        result["choice_G"] = result["choice_Z"] - result["choice_X"]
    return result


def decode(record):
    """Return both group rows and the three equal-weight rows for one seed."""
    arm, seed, backend, split = (record[k] for k in ("arm", "seed", "backend", "split"))
    require(type(seed) is int and (arm, seed) in PANEL and SPLIT[seed] == split,
            ("unregistered arm, seed or split", arm, seed, split))
    require(backend in ("cpu", "cuda"), ("backend", backend))
    groups = record["groups"]
    require(len(groups) == 2 and [g["i"] for g in groups] == [0, 1],
            ("invalid group indices", arm, seed))
    detail, rows = [], []
    for step in STEPS:
        key = dict(backend=backend, arm=arm, seed=seed, split=split, step=step)
        pair = []
        for g in groups:
            p = g.get("pred")
            require((p is not None) == (split == "test"), ("prediction split", key, g["i"]))
            delta = g["delta"][str(step)]
            if "losses" in g:
                cells = g["losses"][str(step)]
                require(len(cells) == 4 and all(len(cell) == 2 and all(map(number, cell))
                                               for cell in cells), ("invalid CE pairs", key))
                require([x-y for x, y in cells] == list(delta), ("stored delta disagrees", key))
                require(step != 34 or delta[:2] == delta[2:], ("step 34 suffix", key))
            values = measure(delta, p if step == 48 else None)
            pair.append(values)
            detail.append(dict(key, i=g["i"], **values))
        row = dict(key)
        for k in SCORES:
            x, y = pair[0][k], pair[1][k]
            row[k] = (x+y)/2 if x is not None else None
            row["half_"+k] = (x-y)/2 if x is not None else None
        rows.append(row)
    return detail, rows


def load(directory, partial=False):
    directory = Path(directory)
    require(directory.is_dir(), ("missing input directory", str(directory)))
    detail, rows, keys, platforms = [], [], set(), set()
    for path in sorted(directory.glob("memory-*.json")):
        job = json.loads(path.read_bytes())
        require(not job.get("smoke", False), ("smoke data", path.name))
        a, s = job["arm"], job["seed"]
        require(path.name == f"memory-{a}-{s}.json" and (a, s) not in keys,
                ("filename or duplicate", path.name))
        keys.add((a, s))
        platforms.add(job["backend"])
        parts, units = decode(job)
        detail.extend(parts)
        rows.extend(units)
    require(len(platforms) <= 1, "do not pool cpu and cuda")
    require(partial or keys == PANEL, ("missing jobs", sorted(PANEL-keys)))
    return detail, rows


def fair_sign(wins, losses):
    """Two-sided exact sign test under independent fair non-tied signs."""
    n = wins+losses
    tail = sum(math.comb(n, j) for j in range(min(wins, losses)+1))
    return min(1., 2*tail/(2**n))


def lower_tail(n, k, p):
    """Bound P(total <= k) for independent indicators with mean probability >= p."""
    best, cdf, shortfall = 1., 0., 0.
    for j in range(n):
        cdf += math.comb(n, j)*p**j*(1-p)**(n-j)
        shortfall += cdf
        if j >= k:
            best = min(best, shortfall/(j+1-k))
    return best


@lru_cache(maxsize=None)
def rate_upper(n, k):
    if k == n:
        return 1.
    lo, hi = 0., 1.
    for _ in range(54):
        p = (lo+hi)/2
        if lower_tail(n, k, p) < .025:
            hi = p
        else:
            lo = p
    return hi


def describe(xs, half):
    """One number and one signed half-difference per independent seed."""
    n = len(xs)
    require(0 < n == len(half) <= 16 and all(map(number, (*xs, *half))),
            "invalid seed data")
    avg = mean(xs)
    wins = sum(x > 0 for x in xs)
    losses = sum(x < 0 for x in xs)
    fixed = math.fsum(d*d for d in half)/n**2
    out = dict(n=n, mean=avg, median=median(xs), se_fixed=math.sqrt(fixed),
               wins=wins, ties=n-wins-losses, losses=losses,
               sign_p=fair_sign(wins, losses), rate_low=1-rate_upper(n, n-wins),
               rate_high=rate_upper(n, wins))
    if n > 1:
        sd = stdev(xs)
        se = sd/math.sqrt(n)
        loo = [mean(xs[:i]+xs[i+1:]) for i in range(n)]
        out.update(sd=sd, se=se, t_low=avg-T975[n-1]*se, t_high=avg+T975[n-1]*se,
                   between_var=sd*sd-n*fixed, loo_min=min(loo), loo_max=max(loo))
    return out


def screen(scope, step, name, d, test_m, complete):
    threshold = min_wins = None
    if step == 48 and scope == "all" and name == "M":
        threshold, min_wins = TAU**2, 12
    if step == 48 and scope == "test":
        if name == "G":
            threshold, min_wins = max(0., FRACTION*test_m), 7
        elif name == "H":
            threshold, min_wins = 0., 7
        elif name in CONTROLS:
            threshold = 0.
    flag = "descriptive"
    if threshold is not None:
        passed = d["mean"] > threshold and d["wins"] >= (min_wins or 0)
        flag = ("pass" if passed else "fail") if complete else "pending"
    return dict(threshold=threshold, min_wins=min_wins, screen=flag)


def summarize(rows, complete):
    """Summarize seed rows. No test result may be promoted in partial mode."""
    keys = {(r["arm"], r["seed"], r["step"]) for r in rows}
    expected = {(a, s, t) for a, s in PANEL for t in STEPS}
    require(len(keys) == len(rows) and keys <= expected, "duplicate or invalid seed rows")
    require(not complete or keys == expected, "incomplete primary panel")
    require(len({r["backend"] for r in rows}) <= 1, "mixed backends")
    require(all(SPLIT[r["seed"]] == r["split"] for r in rows), "changed split")
    summary = []
    for arm, scope, step in product(ARMS, ("all", "fit", "test"), STEPS):
        unit = [r for r in rows if r["arm"] == arm and r["step"] == step
                and (scope == "all" or scope == r["split"])]
        if not unit:
            continue
        scores = SCORES if scope == "test" and step == 48 else MEMORY
        for k in scores:
            info = describe([r[k] for r in unit], [r["half_"+k] for r in unit])
            gate = screen(scope, step, k, info, mean(r["M"] for r in unit), complete)
            summary.append(dict(backend=unit[0]["backend"], arm=arm, scope=scope,
                                step=step, metric=k, power=1 if k in CHOICES else 2,
                                **info, **gate))
    return summary


def report(summary, complete):
    table = {(x["arm"], x["scope"], x["step"], x["metric"]): x for x in summary}
    backend = summary[0]["backend"] if summary else "—"
    state = "完整面板" if complete else "进度核对，暂不判定"
    lines = ["# 首批记忆与提前预测的独立统计复算", "",
             f"设备 {backend}。{state}。每个起点先平均两组，一次初始化只计一次。"
             "校准组和盲测组都可用于记忆估计。预测得分只取盲测组第 48 步。", "",
             "记忆与风险降低以每图交叉熵的平方计，表内乘 10¹²。择优收益按每图 nats 计，表内乘 10⁶。"
             "均值区间使用跨起点的双侧 95% t 近似。"
             "双侧符号检验剔除平局，正号概率区间则将平局计为未胜。"
             "各区间按单项计算，不能把小样本信号视为独立复验。见[统计说明](../STATS.md)。", ""]

    def section(title, entries):
        lines.extend(["### " + title, "",
                      "|统计量|均值|中位数|均值区间|正 / 总数|符号 p|正号概率区间|剔一范围|门槛|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
        for label, x in entries:
            def scaled(value):
                return f"{value*10**(6*x['power']):+.3f}" if value is not None else "—"

            def span(low, high):
                return f'[{scaled(x[low])}, {scaled(x[high])}]' if low in x else "—"

            flag = {"pass": "通过", "fail": "未通过", "pending": "待定",
                    "descriptive": "—"}[x["screen"]]
            lines.append(f"|{label}|{scaled(x['mean'])}|{scaled(x['median'])}|"
                         f"{span('t_low', 't_high')}|{x['wins']}/{x['n']}|{x['sign_p']:.4g}|"
                         f"[{x['rate_low']:.3f}, {x['rate_high']:.3f}]|"
                         f"{span('loo_min','loo_max')}|{flag}|")
        lines.append("")

    for arm, name in (("W", "预热 AdamW"), ("R", "RAdam")):
        if (arm, "all", 48, "M") not in table:
            continue
        lines.extend(["## " + name, ""])
        if complete:
            gates = [x for x in summary if x["arm"] == arm and x["screen"] == "fail"]
            fail = "、".join(x["metric"] for x in gates)
            lines.extend([f"未通过的判据为 {fail}。" if fail else "本组各项工程判据通过。", ""])
        entries = [(f"{t} 步 {k}", table[arm, "all", t, k]) for t in STEPS
                   for k in ("A", "M", "AM")]
        entries.extend((f"48 步 {k}", table[arm, "all", 48, k])
                       for k in ("BD", "BSD", "total", "M_margin", "M_fraction"))
        entries.extend((label, table[arm, part, 48, "M"])
                       for label, part in (("校准 M", "fit"), ("盲测 M", "test"))
                       if (arm, part, 48, "M") in table)
        section("首批对后续损失的影响", entries)
        if (arm, "test", 48, "G") in table:
            section("盲测预测的交叉风险降低", [(k, table[arm, "test", 48, k]) for k in GAINS])
            section("盲测择优相对抛硬币的收益及两法之差", [
                ("Z 减 X" if k == "choice_G" else k.removeprefix("choice_"),
                 table[arm, "test", 48, k]) for k in CHOICES if k != "choice_zero"])
    lines.extend(["M 是未知后续时的记忆，AM 是 A 减 M。第 34 步尚无后续，重复行不增加样本。"
                  "G、H 分别以即时特征和零预测为对照。正改进表示加入自由响应后的交叉风险更低。"
                  "同容量的三项比较仅要求均值严格为正。"
                  "择优收益为次要观察量，未扣候选及特征计算成本。", "",
                  "M 的门槛为全组均值大于 100，至少 12/16 为正。"
                  "盲测 G、H 均要求均值正且至少 7/8 为正。G 还须超过盲测 M 均值的十分之一。"
                  "预先选定的两种优化器分别判断，评分、区间和判据均不跨设备合并。", ""])
    return "\n".join(lines)


def process(directory, out, partial=False):
    """Read a single platform. Return one flat record per seed and time."""
    detail, rows = load(directory, partial)
    complete = not partial
    summary = summarize(rows, complete)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    for suffix, fields, source in (("", SEED_FIELDS, rows), ("-groups", GROUP_FIELDS, detail),
                                   ("-summary", SUMMARY_FIELDS, summary)):
        with (out / f"statistical{suffix}.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in source:
                writer.writerow({k: format(v, ".16g") if isinstance(v, float) else v
                                 for k, v in row.items()})
    (out / "statistical.md").write_text(report(summary, complete), encoding="utf8", newline="\n")
    return rows


def tests():
    """Exact finite populations and adversarial examples, no data or filesystem."""
    # L = B(2 + 3S + 5D + 7SD) plus any component independent of B.
    toy = []
    for a, b, s1, s2, d1, d2 in product((-1, 1), repeat=6):
        delta = [(a-b)*(2+3*s+5*d+7*s*d) for s, d in product((s1, s2), (d1, d2))]
        pred = dict(zero=0, raw=0, X=a-b, Z=2*(a-b), grad=3*(a-b), move=0, brier=a-b)
        result = measure(delta, pred)
        mirror = measure([-x for x in delta], {k: -x for k, x in pred.items()})
        require(all(result[k] == mirror[k] for k in SCORES), "branch swap")
        toy.append(result)
    expected = dict(M=4, AM=9, A=13, BD=25, BSD=49, total=87,
                    R_zero=4, R_X=1, R_Z=0, G=1, H=4, X0=3, Z_grad=1,
                    choice_zero=0, choice_Z=1, choice_G=0)
    for k, y in expected.items():
        require(mean(x[k] for x in toy) == y, ("population mean", k))
    require(measure([1, 0, 0, -1])["M"] < 0, "keep negative estimates")
    before = measure([2, -1, 2, -1])
    require(before["AM"] == before["BSD"] == 0 and before["A"] == before["M"],
            "no suffix at 34")
    seeds = describe([1., 2., 3.], [1., 2., 1.])
    require(math.isclose(seeds["se_fixed"]**2, 6/9) and seeds["between_var"] == -1,
            "two replicate variance")
    require(fair_sign(7, 1) == 18/256 and fair_sign(0, 0) == 1., "sign test")
    require(math.isclose(rate_upper(8, 0), 1-.025**(1/8)), "no wins endpoint")
    require(math.isclose(rate_upper(8, 8), 1.), "all wins endpoint")
    probs = (0.02, .24, .57, .93)
    freqs = [0.]*(len(probs)+1)
    for bits in product((0, 1), repeat=len(probs)):
        freqs[sum(bits)] += math.prod(p if x else 1-p for p, x in zip(probs, bits))
    for k in range(len(freqs)):
        require(sum(freqs[:k+1]) <= lower_tail(len(probs), k, mean(probs))+1e-12,
                "heterogeneous tail inequality")
    for metric, scope, wins, boundary in (("M", "all", 12, TAU**2),
                                          ("G", "test", 7, .1), ("H", "test", 7, 0.)):
        def result(value, n, complete):
            return screen(scope, 48, metric, dict(wins=n, mean=value), 1., complete)["screen"]

        require(result(boundary, wins, True) == "fail"
                and result(boundary+1, wins-1, True) == "fail"
                and result(boundary+1, wins, True) == "pass"
                and result(boundary+1, wins, False) == "pending", ("strict threshold", metric))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        tests()
        print("Finite-population, paired-risk and seed-level checks passed.")
    if args.data and args.out:
        records = process(args.data, args.out, args.partial)
        print(f"{len(records)//len(STEPS)}/{len(PANEL)} jobs, {len(records)} seed-time rows")
    elif args.data or args.out or not args.test:
        parser.error("supply --data and --out together, or --test")
