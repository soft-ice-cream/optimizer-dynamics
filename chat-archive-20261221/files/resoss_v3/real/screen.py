"""CPU-only phase screening on held-out acoustic NSynth instrument IDs."""
import csv
import json

import numpy as np
from nsynth import ROOT, HISTORY, load

HORIZONS = (1, 2, 4, 8)
RIDGE = .01
BOOT = 10000


def extrap(z, h):
    phase_step = np.angle(np.sum(z[:, 1:] * z[:, :-1].conj(), axis=1))
    return z[:, -1] * np.exp(1j*h*phase_step)


def features(past, visible, h, seed):
    # No access to the masked harmonic in this function.
    a, b = past[:, :, 0], past[:, :, 1]
    q = b * a.conj()**2
    qs = np.column_stack([q.mean(1), q[:, -3:].mean(1), q[:, -1]])
    own = np.column_stack([b[:, -3:], b.mean(1), extrap(b[:, -4:], h), extrap(b, h)])
    rot = np.exp(2j*np.pi*np.random.default_rng(seed).random(len(b)))
    methods = {}
    for name, carrier in [("paired", visible), ("past_only", extrap(a, h)),
                          ("randomized", visible*rot)]:
        methods[name] = np.column_stack([own, qs * carrier[:, None]**2])
    methods["own"] = own
    return methods, abs(qs[:, 0])


def group_weights(ids):
    u, i, n = np.unique(ids, return_inverse=True, return_counts=True)
    return 1./(len(u)*n[i])


def fit_predict(train_x, train_y, test_x, ids):
    w = group_weights(ids)
    weights, predictions = {}, {}
    for name, x in train_x.items():
        a = x.conj().T * w
        beta = np.linalg.solve((a@x).real + RIDGE*np.eye(x.shape[1]), (a@train_y).real)
        weights[name] = beta.tolist()
        predictions[name] = test_x[name]@beta
    for key, idx in [("hold", 2), ("extrap", 5)]:
        z = train_x["own"][:, idx]
        scale = float(np.clip((w*z.conj()@train_y).real / max(w@abs(z)**2, 1e-15), 0, 1))
        weights[key+"_decay"] = scale
        predictions[key] = test_x["own"][:, idx]
        predictions[key+"_decay"] = scale * predictions[key]
    predictions["transport"] = test_x["paired"][:, 6]
    predictions["zero"] = np.zeros_like(predictions["transport"])
    return weights, predictions


def summarize(losses, ids, mask):
    groups = np.unique(ids[mask])
    if not groups.size:
        return {"instruments": 0}
    by_inst = {k: np.array([v[(ids == g) & mask].mean() for g in groups]) for k,v in losses.items()}
    mse = {k: float(v.mean()) for k,v in by_inst.items()}
    draws = np.random.default_rng(881).integers(0, len(groups), (BOOT, len(groups)))
    summary = dict(instruments=len(groups), notes=int(mask.sum()), mse=mse, comparisons={})
    for base, alt in [("own", "paired"), ("past_only", "paired"), ("randomized", "paired"),
                      ("extrap_decay", "paired"), ("hold_decay", "paired"), ("own", "transport")]:
        a, b = by_inst[base], by_inst[alt]
        dist = 100*(1-b[draws].mean(1)/a[draws].mean(1))
        diff = a[draws].mean(1) - b[draws].mean(1)
        summary["comparisons"][f"{alt}_over_{base}"] = dict(
            reduction_pct=float(100*(1-b.mean()/a.mean())),
            ci95_pct=np.percentile(dist, [2.5,97.5]).tolist(),
            diff=float(a.mean()-b.mean()), diff_ci95=np.percentile(diff, [2.5,97.5]).tolist(),
            improved_instruments=int((b < a).sum()))
    return summary


def main():
    tr, train_ids, train_notes, train_counts = load("train")
    te, ids, notes, test_counts = load("test")
    assert set(train_ids).isdisjoint(ids)
    weights, runs = {}, []
    for h in HORIZONS:
        target_idx = HISTORY+h-1
        xt, _ = features(tr[:, :HISTORY], tr[:, target_idx, 0], h, 9321+h)
        xv, coherence = features(te[:, :HISTORY], te[:, target_idx, 0], h, 7331+h)
        w, pred = fit_predict(xt, tr[:, target_idx, 1], xv, train_ids)
        weights[str(64*h)] = w
        y = te[:, target_idx, 1]
        losses = {k: abs(z-y)**2 for k,z in pred.items()}
        assert all(np.isfinite(v).all() for v in losses.values())
        runs.append(losses)
    pooled = {k: np.mean([r[k] for r in runs], 0) for k in runs[0]}
    all_mask = np.ones(len(te), dtype=bool)
    out = dict(train=train_counts, test=test_counts, ridge=RIDGE,
               disjoint_instruments=True, bootstrap=BOOT,
               pooled=summarize(pooled, ids, all_mask), ms={}, coherence={})
    for h,r in zip(HORIZONS, runs):
        out["ms"][str(64*h)] = summarize(r, ids, all_mask)
    for label, mask in [("high", coherence >= .8), ("low", coherence < .8)]:
        out["coherence"][label] = summarize(pooled, ids, mask)
    for name,values in [("screen",out),("train_weights", weights)]:
        (ROOT/f"{name}.json").write_text(json.dumps(values, indent=2, allow_nan=False), encoding="utf-8")
    with (ROOT/"by_note.csv").open("w", newline="",encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["instrument","note","gap_ms","coherence",*pooled])
        for j, (instrument, note) in enumerate(zip(ids, notes)):
            for h, r in zip(HORIZONS, runs):
                writer.writerow([instrument,note,64*h,coherence[j],*[r[k][j] for k in pooled]])
    with (ROOT/"by_instrument.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["instrument","notes","avg_coherence",*pooled])
        for g in np.unique(ids):
            m = ids == g
            writer.writerow([g, int(m.sum()), coherence[m].mean(), *[v[m].mean() for v in pooled.values()]])
    (ROOT/"train_notes.txt").write_text("\n".join(train_notes)+"\n",encoding="utf-8")
    print("train/test", train_counts, test_counts)
    print("MSE", {k:round(v,5) for k,v in out["pooled"]["mse"].items()})
    for key, v in out["pooled"]["comparisons"].items():
        print(key, round(v["reduction_pct"],2), np.round(v["ci95_pct"],2), v["improved_instruments"])
    for name, v in {**out["ms"], **out["coherence"]}.items():
        c = v["comparisons"]["paired_over_own"]
        print(name, v["instruments"], v["notes"], round(c["reduction_pct"],2), np.round(c["ci95_pct"],2))


if __name__ == "__main__":
    main()
