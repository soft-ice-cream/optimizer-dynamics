"""Post-hoc timing check. Same RR histories, early vs delayed scoring."""
from pool_leak_mlp import (SOURCE, TASKS, P, K, U, W, np, plans, epoch,
                           prefix, evaluate, save, time)
from pool_window import OUT
import csv


def check(task, split, record):
    info, state = record
    with np.load(SOURCE/f"data_{task}_{split}.npz") as f:
        x, y, xv, yv = (f[k] for k in ("x", "y", "xv", "yv"))
    key = [73433, task, split]
    ids = plans(len(x), 40, P, key)
    np.testing.assert_array_equal(ids[:K], plans(len(x), K, P, key))
    bars = []
    for order in ids:
        state, mean = epoch(task, x, y, state, order, info["rate"])
        bars.append(mean)
    row = dict(task=TASKS[task], split=split, level=info["level"], lr=info["rate"])
    for start, label in [(0, "early"), (24, "late")]:
        vals = []
        for weights in [U, W]:
            params = np.einsum("j,jpq->pq", weights, bars[start:start+K])
            vals.append(evaluate(task, xv, yv, params))
        (ru, gu), (rw, gw) = vals
        assert gu > 1.e-14 and gw > 1.e-14
        row.update({label+"_r":gw/gu, label+"_G_u":gu, label+"_G_w":gw, label+"_dR":rw-ru})
    return row


if __name__ == "__main__":
    with (OUT/"pool_leak_mlp.csv").open(encoding="utf-8") as f:
        original = {(a["task"],int(a["split"]),int(a["level"])):a for a in csv.DictReader(f)
                    if a["level"] == a["future"]}
    rows, summary = [], []
    t = time.perf_counter()
    for task in range(3):
        for r in range(500, 520):
            for entry in prefix(task, r):
                result = check(task, r, entry)
                ref = original[result["task"], r, result["level"]]
                for field, name in (("r","r"),("gu","G_u"),("gw","G_w"),("delta_risk","dR")):
                    np.testing.assert_allclose(result["early_"+name], float(ref[field]),
                                               atol=1e-14, rtol=1e-12)
                rows.append(result)
        for level in (0, 1):
            x = [row for row in rows if row["task"]==TASKS[task] and row["level"]==level]
            e, l = [np.array([a[name+"_r"] for a in x]) for name in ("early", "late")]
            summary.append(dict(task=TASKS[task], lr=x[0]["lr"], early=np.median(e), late=np.median(l),
                                early_wins=int((e<1).sum()), late_wins=int((l<1).sum()),
                                switch_to_kay=int(((e>1)&(l<1)).sum()),
                                switch_to_uniform=int(((e<1)&(l>1)).sum())))
            print(summary[-1], round(time.perf_counter()-t, 1))
    save("pool_leak_time", rows)
    save("pool_leak_time_summary", summary)
