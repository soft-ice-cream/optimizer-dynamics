"""Read-only independent audit of the two frozen experiments.

Run with python -B confirm_new.py. Only results/confirm_new.json is written.
There are no imports from the experimental implementation. Stored logits/sums
are the starting point; model metadata and graph observations are cross-checks.
"""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np
import scipy
from scipy.special import betainc, ndtri, stdtrit

ROOT = Path(__file__).resolve().parent / "results"
GRAPH = [(5, 1.), (5, .5), (10, 1.), (10, .5)]
SENSORS = ("analog", "bit")
GRAPH_KEYS = "neural first uncalibrated prior raw linear ablate fixed_cal fixed vector nri mmse".split()
G_OTHER = "first raw linear ablate uncalibrated fixed_cal vector nri".split()
WAVE = {"half": 128, "full": 16, "short": 128}
METHODS = ("ind pair triple shuffled ind4 pair4 gn_ind gn_pair gn_triple "
           "scaled_pair scaled_triple fisher phys_ind phys_pair phys_triple").split()
W_PAIRS = [("triple", m) for m in "pair shuffled ind4 pair4 fisher phys_triple".split()]
W_PAIRS += [("gn_triple", "gn_ind"), ("gn_triple", "gn_pair"),
            ("scaled_triple", "triple"), ("scaled_triple", "scaled_pair")]
ALPHA = .05
csv_checks = {}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def archive(folder, stem):
    with np.load(ROOT / folder / (stem + ".npz"), allow_pickle=False) as z:
        return dict(z)


def inventory(folder, names):
    actual = {p.stem for p in (ROOT / folder).glob("*.npz")}
    require(actual == set(names), (folder, actual ^ set(names)))


def compare_csv(name, rows, keys, extra=()):
    """Read reference metrics only after rebuilding them. Check every cell."""
    def index(data):
        unique = {tuple(str(d[k]) for k in keys): d for d in data}
        require(len(unique) == len(data), (name, "nonunique rows"))
        return unique
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        original = index(list(csv.DictReader(f)))
    rebuilt = index(rows)
    require(rebuilt.keys() == original.keys(), (name, original.keys() ^ rebuilt.keys()))
    errors = defaultdict(float)
    tests = {"p", "sign", "holm", "holm_sign"}
    for idx, actual in rebuilt.items():
        old = original[idx]
        require(set(old) == set(actual) - set(extra), (name, idx, set(old) ^ set(actual)))
        for col, ref in old.items():
            obs = actual[col]
            if isinstance(obs, str):
                require(obs == ref, (name, idx, col, obs, ref))
            else:
                diff = abs(float(ref) - obs)
                errors[col] = max(errors[col], diff)
                tol = 0. if col in tests else 5.e-12
                require(math.isclose(obs, float(ref), rel_tol=5.e-10, abs_tol=tol),
                        (name, idx, col, obs, ref))
                if col in tests:
                    require((obs <= ALPHA) == (float(ref) <= ALPHA), (name, idx, col))
    csv_checks[name] = dict(rows=len(rows), cells=len(rows)*len(next(iter(original.values()))),
                            max_abs_by_field=dict(errors))


def avg_ci(data):
    x = np.asarray(data, dtype=float)
    n = x.size
    m = math.fsum(x) / n
    se = math.sqrt(math.fsum((v-m)**2 for v in x)/(n*(n-1)))
    radius = stdtrit(n-1, .975)*se
    return m, m-radius, m+radius, se


def paired(delta, **info):
    m, left, right, se = avg_ci(delta)
    n = len(delta)
    wins = int(np.sum(delta > 0))
    nz = int(np.sum(delta != 0))
    k = min(wins, nz-wins)
    p_sign = min(1., math.ldexp(sum(math.comb(nz, j) for j in range(k+1)), 1-nz))
    df = n-1
    # Integral of the t density in terms of the regularized incomplete beta.
    p = betainc(df/2, .5, df/(df+(m/se)**2)) if se else float(m == 0)
    return dict(**info, delta=m, low=left, high=right, p=p, wins=wins, nz=nz,
                sign=p_sign, primary=1, paired_differences=delta.tolist())


def adjust(rows, count):
    require(len(rows) == count, ("wrong Holm family size", len(rows), count))
    report = {}
    for p, holm in (("p", "holm"), ("sign", "holm_sign")):
        ordered = sorted(rows, key=lambda r: r[p])
        # Direct step-down rejection and adjusted values checked against each other.
        cut = next((j for j, r in enumerate(ordered) if r[p] > ALPHA/(count-j)), count)
        for j, r in enumerate(ordered):
            r[holm] = min(1., max((count-i)*ordered[i][p] for i in range(j+1)))
            require((r[holm] <= ALPHA) == (j < cut), (holm, j, cut))
        report[holm] = dict(positive=sum(r["delta"] > 0 for r in ordered[:cut]),
                            negative=sum(r["delta"] < 0 for r in ordered[:cut]),
                            unresolved=count-cut, minimum=ordered[0][holm])
    return report


def seed_inventory():
    """Enumerate prescribed seeds once per intentionally shared random source.

    Graph methods and sensors share banks. Wave methods of different sample
    sizes use prefixes of the same seed schedule. GPU reruns reuse that schedule.
    """
    used = {}
    def add(role, base, offsets):
        for off in offsets:
            val = base+off
            require(val not in used, ("overlap", val, role, used.get(val)))
            used[val] = role
    for i in range(12):
        s = 1260000000+100000*i
        for k in range(8):
            add("graph/isolated", s+10*k, (0, 1))
        for k in range(4):
            add("graph/cal", s+3000+10*k, (0, 1))
        add("graph/isolated_fit", s, (5000,))
        for j, (n, _) in enumerate(GRAPH):
            train = 1270000000+100000*i+10000*j
            for k in range(math.ceil((6144//n)/256)):
                add("graph/labelled", train+10*k, (0, 1, 2))
            add("graph/labelled_fit", train, (5000, 5001))
            for k in range(4):
                add("graph/test", 1280000000+100000*i+10000*j+10*k, (0, 1, 2))
    offsets = (0, 1, 2, 8, 9)
    for i, n in enumerate(WAVE.values()):
        for t in range(8):
            s = 870000000+1000000*i+30000*t
            add("wave/order_fit", s, (66, 10000))
            for off in (0, 3000):
                # Independent fourfold training uses 12,288 parents per class,
                # in blocks of 512. Smaller designs reuse subsets.
                for k in range(24):
                    add("wave/averaged", s+off+100*k, offsets)
                add("wave/physical", s+off+12000, offsets)
        for block in range(n*2048//16384):
            for split, role in enumerate(("cal", "null", "alt")):
                add("wave/"+role, 880000000+5000000*i+10000*block+1000*split, offsets)
    split = defaultdict(list)
    for s, key in used.items():
        split[key].append(s)
    return dict(distinct=len(used), collisions=0, by_role={
        name: dict(n=len(ids), first=min(ids), last=max(ids)) for name, ids in split.items()})


def graph_replay(rep, setting):
    """Replay only test inputs. Merge adjacent half kicks independently of production code."""
    n, lam = GRAPH[setting]
    ii, jj = np.triu_indices(n, 1)
    labels = []
    digest = hashlib.sha256()
    h = .06/32
    shape = (256, n)
    for b in range(4):
        seed = 1280000000+rep*100000+setting*10000+b*10
        g = np.random.default_rng(seed)
        amp = np.sqrt(2*g.uniform(.45, 1.85, shape))
        phase = g.uniform(-np.pi, np.pi, shape)
        q, p = amp*np.cos(phase), -amp*np.sin(phase)
        force = g.uniform(.18, .75, shape)
        gamma = g.uniform(.055, .22, shape)
        angle = 2*np.pi/32 + h*g.uniform(-1.3, 1.3, shape)
        speed = g.uniform(.5, 1.75, shape)*np.sqrt(h)
        sigma = 4*g.uniform(.018, .16, shape)
        damp = np.exp(-2*gamma*h)
        thermal = np.sqrt(force*(1-damp*damp))
        g = np.random.default_rng(seed+1)
        kicks = g.standard_normal((384, *shape))
        angles = angle + speed*g.standard_normal((384, *shape))
        measured = sigma[..., None]*g.standard_normal((*shape, 192))
        edges = np.random.default_rng(seed+2).random((256, len(ii))) < .5
        labels.append(edges)
        adjacency = np.zeros((256, n, n))
        adjacency[:, ii, jj] = adjacency[:, jj, ii] = edges
        for step in range(383):
            if step % 2 == 0:
                measured[..., step//2] += q
            if step == 382:
                break
            source = (adjacency @ q[..., None])[..., 0]
            p = damp*(p - (h*lam if step else .5*h*lam)*source) + thermal*kicks[step]
            c, s = np.cos(angles[step]), np.sin(angles[step])
            q, p = q*c+p*s, p*c-q*s
        digest.update(np.packbits(measured >= 0).tobytes())
    return np.vstack(labels), digest.hexdigest()


def graph_models():
    rows, names, cal_errors = [], [], []
    for r in range(12):
        names.append(f"ready_{r:02d}")
        require(archive("graph_weights", names[-1])["complete"] == 1, names[-1])
        for sensor in SENSORS:
            for j in range(-1, 4):
                for k in (("fixed", "linear", "neural", "raw", "ablate") if j < 0 else ("vector", "nri")):
                    name = f"{r:02d}_{sensor}_{k}" + (f"_{j}" if j >= 0 else "")
                    names.append(name)
                    w = archive("graph_weights", name)
                    if j >= 0:
                        n = GRAPH[j][0]
                        seed = 1270000000+r*100000+j*10000+5000
                        params = sum(v.size for key, v in w.items() if key.startswith("net_"))
                        expect = dict(kind=k, graphs=6144//n, signed=int(sensor == "bit"), n_train=n,
                                      batch=48, width=24 if k == "vector" else 32, dropout=.25,
                                      steps=400, num_parameters=params)
                        for key, val in expect.items():
                            require(w[key] == val, (name, key, w[key], val))
                    else:
                        seed = 1260000000+r*100000
                        params = sum(v.size for key, v in w.items()
                                     if key == "coef" or (key[0] in "wb" and key[1:].isdigit()))
                        if k not in ("fixed", "linear"):
                            require(w["depth"] == 2 and w["skip"] == int(k != "ablate")
                                    and w["kind"] == ("raw" if k == "ablate" else "full")
                                    and len(w["w0"]) == 32, name)
                        c, v, q = (float(w["cal_"+t]) for t in ("inner", "var", "q"))
                        require(min(v, q) > 0, name)
                        scale, info = (c/v, c*c/(v*q)) if c > 0 else (0., 0.)
                        cal_errors += [abs(float(w["cal_scale"])-scale), abs(float(w["cal_info"])-info)]
                    require(w["seed"] == seed, (name, w["seed"], seed))
                    fields = ("fit_seconds", "cal_seconds", "sim_seconds", "cal_scale",
                              "cal_info", "cal_var", "cal_inner", "cal_q")
                    rows.append(dict(rep=r, sensor=sensor, key=k, setting=j, params=params,
                                     seed=seed, **{f: float(w.get(f, 0)) for f in fields}))
    inventory("graph_weights", names)
    require(max(cal_errors) < 1.e-12, max(cal_errors))
    compare_csv("graph_training", rows, ("rep", "sensor", "key", "setting"))
    return dict(models=len(rows), ready_files=12, calibration_max_error=max(cal_errors),
                isolated_nodes=4096, calibration_nodes=2048, supervised_nodes_per_fit=6140)


def graph_metrics(y, z):
    require(z.shape == y.shape and np.isfinite(z).all(), z.shape)
    z = np.asarray(z, dtype=np.float64)
    pos = z[y]
    neg = np.sort(z[~y])
    twice = np.searchsorted(neg, pos, "right") + np.searchsorted(neg, pos, "left")
    auc = int(twice.sum())/(2*len(neg)*len(pos))
    err = np.where(y, -z, z)
    loss = np.maximum(err, 0.) + np.log1p(np.exp(-np.abs(err)))
    return dict(auc=auc, acc=int(np.count_nonzero((z > 0) == y))/y.size, bce=float(loss.mean()))


def graph_audit():
    fits = graph_models()
    raw, means, diffs, replay, names = [], [], [], [], []
    for j, (n, lam) in enumerate(GRAPH):
        groups = {sensor: defaultdict(list) for sensor in SENSORS}
        for r in range(12):
            labels, digest = graph_replay(r, j)
            replay.append(dict(rep=r, setting=j, label_count=labels.size,
                               positives=int(labels.sum()), sign_digest=digest))
            parts = [f"{r:02d}_{s}_{j}" for s in SENSORS] + [f"ep_{r:02d}_{j}"]
            names.extend(parts)
            a, b, ep = [archive("graph_scores", s) for s in parts]
            for batch, name in zip((a, b, ep), parts):
                require(np.array_equal(batch["labels"], labels), ("edge mismatch", name))
                require(str(batch["code"]) == digest, ("sign hash mismatch", name))
            for obs, sensor in zip((a, b), SENSORS):
                logits = dict(zip(obs["keys"].tolist(), obs["pred"], strict=True))
                require(len(obs["keys"]) == len(GRAPH_KEYS) and set(logits) == set(GRAPH_KEYS), parts)
                if sensor == "bit":
                    logits["probit"] = ep["logit"]
                for k, z in logits.items():
                    vals = graph_metrics(labels, z)
                    raw.append(dict(setting=j, n=n, lam=lam, sensor=sensor, rep=r, key=k, **vals))
                    groups[sensor][k].append(vals)
        for sensor, g in groups.items():
            base = dict(setting=j, n=n, lam=lam, sensor=sensor)
            bce = {}
            for k, rows in g.items():
                bce[k] = np.array([v["bce"] for v in rows])
                m, lo, hi, _ = avg_ci(bce[k])
                means.append(dict(**base, key=k, auc=math.fsum(v["auc"] for v in rows)/12,
                                  acc=math.fsum(v["acc"] for v in rows)/12, bce=m, low=lo, high=hi,
                                  reps=12, graphs=12288))
            for k in G_OTHER + (["probit"] if sensor == "bit" else []):
                diffs.append(paired(bce[k]-bce["neural"], **base, key="neural", other=k))
        print("Replayed 12 graph splits", j, flush=True)
    inventory("graph_scores", names)
    require(len(set(d["sign_digest"] for d in replay)) == 48, "repeated graph input")
    verdict = adjust(diffs, 68)
    compare_csv("graph_test_raw", raw, ("setting", "sensor", "rep", "key"))
    compare_csv("graph_test_means", means, ("setting", "sensor", "key"))
    compare_csv("graph_test_compare", diffs, ("setting", "sensor", "key", "other"),
                extra=("paired_differences",))
    return dict(fits=fits, score_files=len(names), test_replays=replay, raw=raw, means=means,
                comparisons=diffs, decisions=verdict)


def inspect_wave_model(w, method, name):
    counters = [int(v) for k, v in w.items() if k.endswith("num_batches_tracked")]
    require(counters == ([] if method.startswith("gn_") else [640]*8), (name, counters))
    params = sum(v.size for k, v in w.items() if k.endswith((".weight", ".bias")))
    require(params == 41841, (name, params))
    return params


def wave_models():
    rows, names, missing, extra = [], [], [], []
    overrides = defaultdict(set)
    for case in WAVE:
        for rep in range(8):
            for method in METHODS:
                name = f"{case}_{rep:02d}_{method}"
                names.append(name)
                w = archive("wave_models", name)
                params = inspect_wave_model(w, method, name)
                # The first archives predate device metadata. Distinguish the
                # published script's defaults from independently attested fields.
                require(("device" in w) == ("datadev" in w), name)
                if "device" not in w:
                    missing.append(name)
                dev = str(w.get("device", "cuda"))
                physical = method.startswith("phys_")
                source = str(w.get("datadev", "cuda" if physical else "numpy"))
                require(dev in {"cpu", "cuda"} and source in ({"cpu", "cuda"} if physical else {"numpy"}), name)
                rows.append(dict(case=case, rep=rep, method=method, n=24576 if method.endswith("4") else 6144,
                                 params=params, sim_seconds=float(w["time"][0]), train_seconds=float(w["time"][1]),
                                 device=dev, data_device=source))
                if dev == "cpu":
                    extra.append(name)
                    alt = archive("wave_extra", name)
                    inspect_wave_model(alt, method, name)
                    require(str(alt["device"]) == "cuda", name)
                    overrides[case].add(f"{method}_{rep}")
                    if method == "triple" and case == "full":
                        for target in ("half", "short"):
                            overrides[target].add(f"transfer_{rep}")
    inventory("wave_models", names)
    inventory("wave_extra", extra)
    require(len(extra) == 25, len(extra))
    compare_csv("wave_training", rows, ("case", "rep", "method"))
    return dict(models=len(names), no_device_metadata=len(missing), defaulted_cuda=missing,
                explicit_cuda=len(names)-len(missing)-len(extra), cpu_then_refit=extra,
                cpu_simulations=sum(r["data_device"] == "cpu" for r in rows),
                updated_columns={k: sorted(v) for k, v in overrides.items()}), overrides


def wilson(k, n):
    z = ndtri(.975)
    a = (k+z*z/2)/(n+z*z)
    d = z*math.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return k/n, a-d, a+d


def wave_block(folder, name, expected, n):
    batch = archive(folder, name)
    keys = batch["keys"].tolist()
    values, auc = batch["group"], batch["auc"]
    require(keys[0] == "llr" and set(keys) == set(expected) and len(keys) == len(expected), (folder, name, keys))
    require(str(batch["device"]) == "cuda", (folder, name, batch["device"]))
    require(values.shape == (3, 16384//n, len(keys)) and auc.shape == (len(keys),), (folder, name))
    require(np.isfinite(values).all() and np.all((auc >= 0) & (auc <= 1)), (folder, name))
    # A necessary constraint on empirical AUC. Individual ranks are not archived.
    p = auc * (2 * 16384**2)
    require(np.array_equal(p, np.rint(p)), ("AUC denominator", name))
    return {k: (values[..., i], auc[i]) for i, k in enumerate(keys)}


def wave_case(case, n, methods, overrides, digests):
    keys = ["llr"]+[f"{m}_{i}" for m in methods for i in range(8)]
    blocks, added = [], []
    error, auc_error = 0., 0.
    for j in range(n*2048//16384):
        name = f"{case}_{j:02d}"
        old = wave_block("wave_scores", name, keys, n)
        new = wave_block("wave_extra_scores", name, {"llr"} | overrides, n)
        error = max(error, float(np.max(np.abs(new["llr"][0]-old["llr"][0]))))
        auc_error = max(auc_error, abs(new["llr"][1]-old["llr"][1]))
        for split in range(3):
            token = hashlib.sha256(old["llr"][0][split].tobytes()).hexdigest()
            require(token not in digests, ("repeated reference", case, j, split))
            digests.append(token)
        blocks.append(old)
        added.append(new)
    require(error < 1.e-10 and auc_error == 0, (case, error, auc_error))
    def combine(parts, key):
        return (np.hstack([b[key][0] for b in parts]),
                math.fsum(b[key][1] for b in parts)/len(parts))
    base = {k: combine(blocks, k) for k in keys}
    cuda = {**base, **{k: combine(added, k) for k in added[0]}}
    check = dict(group_length=n, groups_per_split=2048, blocks=len(blocks),
                 records_per_split=n*2048, reference_max_abs=error, reference_auc_max_abs=auc_error)
    return base, cuda, check


def wave_metrics(table, case, n, methods, models):
    power = {}
    for key, (group, auc) in models.items():
        require(group.shape == (3, 2048), (case, key, group.shape))
        cal, null, alt = group
        size = len(cal)
        k = (size+1)//20
        threshold = np.partition(cal, size-k)[size-k]
        tp = int(np.count_nonzero(alt > threshold))
        fp = int(np.count_nonzero(null > threshold))
        p, lo1, hi1 = wilson(tp, len(alt))
        q, lo0, hi0 = wilson(fp, len(null))
        power[key] = p
        table["stats"].append(dict(case=case, n=n, key=key, threshold=threshold, k=k, power=p,
                                   lo1=lo1, hi1=hi1, false_positive=q, lo0=lo0, hi0=hi0,
                                   auc=auc, groups=size, tp=tp, fp=fp))
        table["tie_counts"].update(dict(
            cal_extra=int(np.sum(cal == threshold))-1, null=int(np.sum(null == threshold)),
            alt=int(np.sum(alt == threshold))))
    paired_power = {}
    for method in methods:
        subset = [f"{method}_{i}" for i in range(8)]
        paired_power[method] = np.array([power[k] for k in subset])
        avg, low, high, _ = avg_ci(paired_power[method])
        rates = [r["false_positive"] for r in table["stats"] if r["case"] == case and r["key"] in subset]
        require(len(rates) == 8, (case, method))
        table["avgs"].append(dict(case=case, n=n, method=method, mean=avg, low=low, high=high,
                                  false_positive=math.fsum(rates)/8, auc=math.fsum(models[k][1] for k in subset)/8,
                                  reps=8))
    for x, y in W_PAIRS:
        table["differences"].append(paired(paired_power[x]-paired_power[y], case=case, key=x, other=y))


def wave_audit():
    meta, overrides = wave_models()
    names = [f"{case}_{j:02d}" for case, n in WAVE.items() for j in range(n*2048//16384)]
    for folder in ("wave_scores", "wave_extra_scores"):
        inventory(folder, names)
    out = {p: dict(stats=[], avgs=[], differences=[], tie_counts=Counter()) for p in ("wave", "wave_gpu")}
    inputs, digests = {}, []
    for case, n in WAVE.items():
        methods = METHODS + ([] if case == "full" else ["transfer"])
        base, alt, inputs[case] = wave_case(case, n, methods, overrides[case], digests)
        wave_metrics(out["wave"], case, n, methods, base)
        wave_metrics(out["wave_gpu"], case, n, methods, alt)
    for prefix, series in out.items():
        series["decisions"] = adjust(series["differences"], 30)
        compare_csv(prefix+"_stats", series["stats"], ("case", "key"), extra=("tp", "fp"))
        compare_csv(prefix+"_avgs", series["avgs"], ("case", "method"))
        compare_csv(prefix+"_differences", series["differences"], ("case", "key", "other"),
                    extra=("paired_differences", "nz", "sign", "holm_sign"))
    changes = []
    for org, new in zip(out["wave"]["stats"], out["wave_gpu"]["stats"], strict=True):
        if org != new:
            require(org["key"] == new["key"] and org["case"] == new["case"] and
                    org["key"] in overrides[org["case"]], (org, new))
            changes.append(dict(case=org["case"], key=org["key"],
                                **{m: new[m]-org[m] for m in ("power", "false_positive", "auc")}))
    compare_csv("wave_device_effect", changes, ("case", "key"))
    flips = []
    def decision(d):
        return int(np.sign(d["delta"])) if d["holm"] <= ALPHA else 0
    for a, b in zip(out["wave"]["differences"], out["wave_gpu"]["differences"], strict=True):
        if decision(a) != decision(b):
            flips.append([a["case"], a["key"], a["other"]])
    return dict(models=meta, blocks=inputs, files_per_version=len(names),
                unique_reference_splits=len(digests), marginal_size_upper_bound=102/2049,
                changes=changes, t_holm_decision_changes=flips, **out)


def main():
    result = {
        "runtime": dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__),
        "scope": ["All graph metrics independently reconstructed from per-edge logits.",
                  "Test labels and signs replayed. Continuous amplitudes and network forwards not archived or replayed.",
                  "Wave group sums are the starting observations. Segment AUROCs are stored block estimates.",
                  "Seed uniqueness is checked on the code schedule after collapsing deliberately shared sources.",
                  "Wave sign tests are descriptive and not part of the frozen wave protocol.",
                  "Missing device metadata are imputed only to reconcile the archived CSV."],
        "alpha": ALPHA, "seeds": seed_inventory(), "waveform": wave_audit(), "graph": graph_audit(),
        "csv_checks": csv_checks}
    report = {k: result["waveform"][k]["decisions"] for k in ("wave", "wave_gpu")}
    report["graph"] = result["graph"]["decisions"]
    report["tables"] = len(csv_checks)
    report["cells"] = sum(v["cells"] for v in csv_checks.values())
    result["summary"] = report
    body = json.dumps(result, allow_nan=False, indent=2, default=lambda x: x.item())
    (ROOT / "confirm_new.json").write_text(body+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

