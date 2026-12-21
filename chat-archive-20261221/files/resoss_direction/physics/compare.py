"""Diagnostic on the first 4096 test records per group. See protocol.md before scoring."""
import sys
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from policy import propose, TIMES
from predict import limited
from vpolicy import va
import numpy as np
import bank

H = 96
GAMMA = .254
COUNT = 4096
DIRECT = ('ridge', 'history', 'bank', 'common_point')
GATED = ('history', 'bank', 'common_point', 'wide273')


def proposals(a, pre, pos):
    """Only observations and nominal sensor location are available."""
    b = np.empty((len(a), H))
    u = np.empty_like(b)
    start = np.empty(len(a), dtype=np.int64)
    for j in range(0, len(a), 128):
        sl = slice(j, j+128)
        b[sl], u[sl] = propose(a[sl], pre[sl], pos[sl])
        start[sl] = va(a[sl], pre[sl], pos[sl], b[sl], u[sl], 'v273')[0]
    assert np.isin(start, np.r_[TIMES, H]).all()
    priors = bank.predict(a, pre, pos, b)
    direct = {'ridge': b, **priors}
    raw = {k: v-b for k, v in priors.items()}
    raw['wide273'] = u
    return start, direct, raw


def gated(b, raw, start):
    mask = np.arange(H)[None, :] >= start[:, None]
    d = limited(b, np.where(mask, raw, 0.))
    assert (d[~mask] == 0).all()
    assert np.max((d*d).mean(1)) <= .25+1.e-10
    assert np.max(np.maximum(d*(d+2*b), 0.).mean(1)) <= .4+1.e-10
    return d


def cvar(x):
    # Average over exactly the top 1%, with a fractional observation at the end.
    if not len(x):
        return np.nan
    a, r = divmod(len(x), 100)
    sx = np.sort(x)[::-1]
    return float((100*sx[:a].sum()+r*sx[a])/len(x))


def summary(i, pack):
    selected = pack['start'] < H
    n_sel = int(selected.sum())
    base = pack['l_ridge']
    independent, controlled = [], []
    for k in DIRECT:
        v = pack['l_'+k]
        independent.append(dict(domain=i, name=k, n=len(base), mse=v.mean(),
            gain_pct=100*(1-v.mean()/base.mean())))
    for k in GATED:
        a, b = pack['ab_'+k].T
        active = a > 0.
        delta = GAMMA*(GAMMA*a-2*b)
        zero = int((selected & ~active).sum())
        nonpos = int((selected & (b <= 0.)).sum())
        floor = int((active & (b <= 0.)).sum())
        bad = int((delta > 0.).sum())
        assert floor + zero == nonpos
        assert (active <= selected).all() and (delta[~active] == 0.).all()
        controlled.append(dict(domain=i, name=k, gamma=GAMMA, n=len(base), selected=n_sel,
            active=int(active.sum()), zero_n=zero, zero_gate=zero/n_sel,
            nonpos_n=nonpos, nonpos_gate=nonpos/n_sel,
            floor_n=floor, floor_gate=floor/n_sel, floor_active=floor/active.sum() if active.any() else np.nan,
            wrong_n=bad, wrong_gate=bad/n_sel, wrong_active=bad/active.sum() if active.any() else np.nan,
            cvar_gate=cvar(delta[selected]), cvar_active=cvar(delta[active]),
            effective=(delta < 0.).mean(), material=(delta <= -.01).mean(),
            mse=(base+delta).mean(), mse_gate=(base+delta)[selected].mean(),
            gain_pct=-100*delta.mean()/base.mean()))
    return independent, controlled


def evaluate(i):
    path = HERE.parent/'work'/f'test{i}.npz'
    with np.load(path) as f:
        a, pre, pos = [f[k][:COUNT].copy() for k in ('a', 'pre', 'pos')]
    assert a.shape == (COUNT, 2*H)
    start, direct, raw = proposals(a, pre, pos)
    b = direct['ridge']
    aux = {name: gated(b, v, start) for name, v in raw.items()}
    with np.load(path) as f:
        y = f['y'][:COUNT].copy()
    pack = dict(start=start, pos=pos)
    for name, v in direct.items():
        pack['l_'+name] = ((v-y)**2).mean(1)
    for name, d in aux.items():
        v = np.column_stack(((d*d).mean(1), (d*(y-b)).mean(1)))
        np.testing.assert_allclose(pack['l_ridge']+GAMMA*(GAMMA*v[:,0]-2*v[:,1]),
                                   ((b+GAMMA*d-y)**2).mean(1), atol=2.e-12, rtol=0.)
        pack['ab_'+name] = v
    # Fixed sample rule for offline verification. No selection on target values.
    ids = np.r_[np.flatnonzero(start < H)[:6], np.flatnonzero(start == H)[:3]]
    pack.update(ix=ids, a=a[ids], pre=pre[ids], y=y[ids])
    np.savez_compressed(HERE/f'rows{i}.npz', **pack)
    return summary(i, pack)


def run():
    rows = [[], []]
    for i in range(3):
        direct, gated_scores = evaluate(i)
        print('diagnostic', i, [round(r['mse'], 6) for r in direct], flush=True)
        rows[0].extend(direct)
        rows[1].extend(gated_scores)
    for name, table in zip(('independent', 'controlled'), rows):
        with (HERE/f'{name}.csv').open('w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


if __name__ == '__main__':
    run()
