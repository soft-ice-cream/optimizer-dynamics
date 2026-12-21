"""Post-hoc diagnostic. Separate initial-state and future-path dispersion.
Four independent 32-epoch starts per split, each with 16 RR continuations.
"""
from pool_leak_mlp import (SOURCE, TASKS, P, K, U, W, np, plans, epoch,
                           prefix, forward, save, time, logsumexp)

GROUPS = 4


def gap(task, x, y, params):
    z = forward(x[None], params)[1]
    if task == 2:
        f = z.reshape(GROUPS, P, len(y))
        risk = lambda pred: .5*((pred-y[:, 0])**2).mean(axis=-1)
        r = risk(f)
        m = risk(f.mean(axis=1))
        all_mix = risk(f.mean(axis=(0, 1)))
    else:
        if task == 0:
            lp = (z*y).sum(2)-logsumexp(z, axis=2)
        else:
            lp = -np.logaddexp(0,(1-2*y)*z)[:, :, 0]
        f = lp.reshape(GROUPS, P, len(y))
        r = -f.mean(axis=-1)
        # Keep the group dimension to get individual fixed-start comparisons.
        m = np.log(P)-logsumexp(f, axis=1).mean(axis=1)
        all_mix = np.log(P*GROUPS)-logsumexp(f, axis=(0, 1)).mean()
    within = r.mean(axis=1)-m
    between = m.mean()-all_mix
    total = r.mean()-all_mix
    np.testing.assert_allclose(within.mean()+between, total, rtol=1e-10, atol=1e-14)
    assert min(within)>0 and between>=0
    return total, within, between


def run(task, split, record):
    info, state = record
    rate = info["rate"]
    with np.load(SOURCE/f"data_{task}_{split}.npz") as f:
        x, y, xv, yv = (f[k] for k in ("x", "y", "xv", "yv"))
    # Use the first four histories from the timing check. The new continuations
    # are independent of every one of the original suffixes.
    old = plans(len(x), 24, P, [73433, task, split])
    for ids in old:
        state = epoch(task, x, y, state, ids[:, :GROUPS], rate)[0]
    state = tuple(np.repeat(a, P, axis=0) for a in state)
    bars = []
    for order in plans(len(x), K, GROUPS*P, [73434, task, split]):
        state, avg = epoch(task, x, y, state, order, rate)
        bars.append(avg)
    out = [gap(task, xv, yv, np.einsum("j,jpq->pq", w, bars)) for w in (U,W)]
    (u, gu, bu), (w, gw, bw) = out
    return dict(task=TASKS[task], split=split, level=info["level"], lr=rate,
                U=u, W=w, U_within=gu.mean(), W_within=gw.mean(), U_between=bu, W_between=bw,
                ratio_all=w/u, ratio_cond=gw.mean()/gu.mean(), r_med=np.median(gw/gu),
                wins=int((gw<gu).sum()), delta_within=gw.mean()-gu.mean(), delta_between=bw-bu)


if __name__ == "__main__":
    t = time.perf_counter()
    rows, summary = [], []
    for task, name in enumerate(TASKS):
        for r in range(500,520):
            for record in prefix(task, r):
                rows.append(run(task, r, record))
        for level in (0,1):
            cell = [a for a in rows if a["task"]==name and a["level"]==level]
            values = lambda k: np.array([a[k] for a in cell])
            summary.append(dict(task=name, lr=cell[0]["lr"], pooled=np.median(values("ratio_all")),
                                fixed=np.median(values("ratio_cond")), fixed_wins=int(values("wins").sum()),
                                pooled_wins=int((values("ratio_all")<1).sum()),
                                conditional_wins=int((values("ratio_cond")<1).sum()),
                                dG_within=values("delta_within").mean(), dG_between=values("delta_between").mean()))
            print(summary[-1], round(time.perf_counter()-t, 1))
    save("pool_leak_refork", rows)
    save("pool_leak_refork_summary", summary)
