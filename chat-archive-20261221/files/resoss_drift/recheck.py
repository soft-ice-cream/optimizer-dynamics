"""Recheck paired RR minus IID comparisons using existing outputs only."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'resoss_epoch' / 'out'
OUT = HERE / 'out'
TASKS = ('Digits', 'Wisconsin', 'Diabetes')
FIELDS = ('risk', 'mixture', 'gap')


def inputs(pattern, keys, n):
    df = pd.concat([pd.read_csv(p, float_precision='round_trip')
                    for p in sorted(SOURCE.glob(pattern))], ignore_index=True)
    assert len(df) == n and not df.duplicated(keys).any()
    assert np.isfinite(df.select_dtypes('number')).all().all()
    return df


def save(df, name):
    df = df.copy()
    df['task'] = df.task.map(dict(enumerate(TASKS)))
    df.to_csv(OUT / ('recheck_' + name + '.csv'), index=False)


def paired(rr, iid, resamples):
    assert rr.index.equals(iid.index)
    delta = (rr - iid).to_numpy()
    pos, neg = int((delta > 0).sum()), int((delta < 0).sum())
    p = binomtest(pos, pos + neg).pvalue if pos + neg else 1.
    lo, hi = np.quantile(delta[resamples].mean(1), [.025, .975])
    loo = (delta.sum() - delta) / (len(delta) - 1)
    return dict(rr=rr.mean(), iid=iid.mean(), delta=delta.mean(), median=np.median(delta),
                pos=pos, neg=neg, ties=len(delta)-pos-neg, p_sign=p, lo=lo, hi=hi,
                loo_min=loo.min(), loo_max=loo.max())


def adjust(df):
    order = df.p_sign.sort_values().index
    vals = df.p_sign.loc[order].values * np.arange(len(order), 0, -1)
    df.loc[order, 'p_holm'] = np.minimum(1., np.maximum.accumulate(vals))
    return df


def endpoints():
    df = inputs('terminal_*.csv', ['task', 'sampler', 'r', 'epoch'], 192)
    np.testing.assert_allclose(df.mixture + df.gap, df.risk, rtol=1e-14)
    assert (df.gap >= 0).all()
    summary = pd.read_csv(SOURCE / 'endpoint.csv')
    records, deltas, changes = [], [], []
    for t in range(3):
        draws = np.random.default_rng(51720+t).integers(8, size=(100_000, 8))
        states = {}
        for e in (9, 16, 32, 48):
            d = df[(df.task == t) & (df.epoch == e)].set_index(['sampler', 'r']).sort_index()
            rr, iid = d.loc['rr', list(FIELDS)], d.loc['iid', list(FIELDS)]
            assert list(rr.index) == list(range(420, 428))
            for mode, block in [('rr', rr), ('iid', iid)]:
                s = summary[(summary.task == TASKS[t]) & (summary.sampler == mode)
                            & (summary.epoch == e)]
                np.testing.assert_allclose(block.mean(), s[list(FIELDS)].values[0],
                                           rtol=1e-11, atol=1e-15)
            states[e] = rr, iid
            diff = rr-iid
            np.testing.assert_allclose(diff.risk, diff.gap + diff.mixture, atol=1e-15)
            deltas.append(diff.reset_index().assign(task=t, epoch=e))
            for k in FIELDS:
                records.append(dict(task=t, epoch=e, quantity=k, **paired(rr[k], iid[k], draws)))
        for a in (9, 16, 32):
            for k in FIELDS:
                dr, di = [states[48][j][k]-states[a][j][k] for j in (0, 1)]
                changes.append(dict(task=t, start=a, end=48, quantity=k, **paired(dr, di, draws)))
    table = adjust(pd.DataFrame(records))
    save(table, 'endpoint')
    save(pd.concat(deltas, ignore_index=True), 'per_start')
    change_table = adjust(pd.DataFrame(changes))
    save(change_table, 'changes')
    print(table[table.epoch == 48].to_string(index=False))
    print(change_table[change_table.task == 1].to_string(index=False))


def selections():
    df = inputs('test_*.csv', ['task', 'sampler', 'r', 'method'], 2160)
    ref = pd.read_csv(SOURCE / 'performance.csv')
    rows = []
    for t in range(3):
        draws = np.random.default_rng(53080+t).integers(20, size=(100_000, 20))
        for name, d in df[df.task == t].groupby('method'):
            d = d.set_index(['sampler', 'r']).sort_index()
            rr, iid = d.loc['rr'], d.loc['iid']
            assert list(rr.index) == list(range(500, 520))
            for mode, block in [('rr', rr), ('iid', iid)]:
                a = ref[(ref.task == TASKS[t]) & (ref.sampler == mode) & (ref.method == name)]
                np.testing.assert_allclose(block.loss.mean(), a.loss.values[0], atol=1e-14)
            same = (rr[['eta', 'cos', 'K']] == iid[['eta', 'cos', 'K']]).all(axis=1)
            rows.append(dict(task=t, method=name, matched=int(same.sum()),
                             metric_delta=(rr.metric-iid.metric).mean(),
                             **paired(rr.loss, iid.loss, draws)))
    table = adjust(pd.DataFrame(rows))
    save(table, 'tuned')
    print(table[(table.task == 1) & ~table.method.str.endswith('_same')].to_string(index=False))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    endpoints()
    selections()
