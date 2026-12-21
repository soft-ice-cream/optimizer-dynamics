"""Secondary diagnostics on frozen predictions only. Does not refit or select models."""
from pathlib import Path
import csv
import json
import numpy as np

from nsynth import FS, N, HISTORY, FUTURE, project
from screen import ROOT, summarize


def verify_mask():
    rng = np.random.default_rng(113)
    L = HISTORY+FUTURE
    x = rng.normal(size=(L, N))
    pitch = 69
    k = round(2*440*N/FS)
    X = np.fft.rfft(x, axis=1)
    X[HISTORY:, k] = 0
    masked = np.fft.irfft(X, axis=1)
    a, b = project(x.ravel(),pitch), project(masked.ravel(),pitch)
    assert a is not None and b is not None
    diff = max(float(np.max(abs(a[:, 0]-b[:, 0]))), float(np.max(abs(a[:HISTORY]-b[:HISTORY]))))
    assert diff < 1e-11
    return diff


def main():
    with (ROOT/"by_note.csv").open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    ids = np.asarray([row["instrument"] for row in rows])
    fam = np.asarray([s.split("_")[0] for s in ids])
    notes = np.asarray([row["note"] for row in rows])
    gaps = np.asarray([int(row["gap_ms"]) for row in rows])
    losses = {k: np.asarray([float(row[k]) for row in rows]) for k in list(rows[0])[4:]}
    nonzero = losses["zero"] > .5
    unique = np.unique(ids)
    allrows = np.ones(len(ids),bool)
    primary = json.loads((ROOT/"screen.json").read_text(encoding="utf-8"))["pooled"]
    out = {"max_mask_effect_on_inputs": verify_mask(), "zero_target_frames": int((~nonzero).sum()),
           "zero_target_frames_by_gap_ms": {str(h):int(sum((gaps==h)&(~nonzero))) for h in np.unique(gaps)},
           "affected_notes":len(set(notes[~nonzero])), "affected_instruments":len(set(ids[~nonzero])),
           "total_frames":len(rows)}
    a, b = losses["own"], losses["paired"]
    out["equal_note_reduction_pct"] = float(100*(1-b.mean()/a.mean()))
    inst_a = np.array([a[ids==g].mean() for g in unique])
    inst_b = np.array([b[ids==g].mean() for g in unique])
    assert np.isclose(inst_a.mean(), primary["mse"]["own"])
    assert np.isclose(inst_b.mean(), primary["mse"]["paired"])
    loo = 100*(1-(inst_b.sum()-inst_b)/(inst_a.sum()-inst_a))
    out["leave_one_instrument_out_reduction_pct_range"] = [float(loo.min()),float(loo.max())]
    for label, groups, mask in [("nonzero_only_posthoc", ids, nonzero),
                                ("family_grouped", fam, allrows)]:
        r = summarize(losses, groups, mask)
        out[label] = {"n_groups": r["instruments"],"n_frames":int(mask.sum()), "n_notes":len(set(notes[mask])),
                      "mse":r["mse"], "comparison":r["comparisons"]["paired_over_own"]}
    (ROOT/"checks.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
    for key, value in out.items():
        print(key, value if "comparison" not in str(value) else value["comparison"])


if __name__ == "__main__":
    main()
