"""Recheck the recorded diagnostics, causality and energy budgets without work/."""
from compare import HERE, DIRECT, GATED, COUNT, GAMMA, H, proposals, gated, bank
import csv
import numpy as np


def check(a, b, tol=1.e-10):
    np.testing.assert_allclose(a, b, rtol=0., atol=tol, equal_nan=True)


def table(name):
    with (HERE/f'{name}.csv').open(encoding='utf8') as f:
        return {(int(row['domain']), row['name']): row for row in csv.DictReader(f)}


def tail(x):
    if not len(x):
        return np.nan
    q = np.quantile(x, .99, method='inverted_cdf')
    return q + 100*np.maximum(x-q, 0.).mean()


def check_stats(i, p, direct, gated_stats):
    base = p['l_ridge']
    use = p['start'] < H
    assert len(base) == COUNT and use.any()
    main = HERE.parent/'results'/f'test{i}.npz'
    if main.is_file():
        with np.load(main) as m:
            check(p['start'], m['main'][:COUNT], 0.)
            check(p['pos'], m['pos'][:COUNT], 0.)
            check(base, m['base'][:COUNT])
            check(p['ab_wide273'], m['main__old'][:COUNT, :2])
    for name in DIRECT:
        loss = p['l_'+name]
        row = direct[i, name]
        assert len(loss) == int(row['n']) == COUNT and (loss >= 0).all()
        check(float(row['mse']), np.mean(loss))
        check(float(row['gain_pct']), 100*np.mean(base-loss)/np.mean(base))
    for name in GATED:
        row = gated_stats[i, name]
        ab = p['ab_'+name]
        assert ab.shape == (COUNT, 2) and np.isfinite(ab).all()
        a,b = ab.T
        assert (a>=0.).all() and a.max()<=.25+1.e-10
        assert (b*b <= a*base+1.e-10).all() and (ab[~use] == 0.).all()
        target = GAMMA**2*a-2*GAMMA*b
        active = a>0.
        bad = target>0.
        assert (target[~active] == 0.).all()
        stats = dict(gamma=GAMMA, n=COUNT, selected=use.sum(), active=active.sum(),
            zero_n=(~active & use).sum(), zero_gate=(~active[use]).mean(),
            nonpos_n=(b[use]<=0.).sum(), nonpos_gate=(b[use]<=0.).mean(),
            floor_n=(b[active]<=0.).sum(), floor_gate=(active[use] & (b[use]<=0.)).mean(),
            floor_active=(b[active]<=0.).mean() if active.any() else np.nan,
            wrong_n=bad.sum(), wrong_gate=bad[use].mean(),
            wrong_active=bad[active].mean() if active.any() else np.nan,
            cvar_gate=tail(target[use]), cvar_active=tail(target[active]),
            effective=(target<0.).mean(), material=(target<=-.01).mean(),
            mse=base.mean()+target.mean(), mse_gate=base[use].mean()+target[use].mean(),
            gain_pct=100*(1.-(base+target).sum()/base.sum()))
        assert set(stats) == set(row)-{'domain', 'name'}
        for k, value in stats.items():
            check(float(row[k]), value)


def check_samples(p):
    ix = p['ix']
    expected = np.r_[np.flatnonzero(p['start']<H)[:6], np.flatnonzero(p['start']==H)[:3]]
    check(ix, expected, 0.)
    a, pre, pos, y = p['a'], p['pre'], p['pos'][ix], p['y']
    t,d,u = proposals(a,pre,pos)
    check(t,p['start'][ix],0.)
    for name in DIRECT:
        check(((d[name]-y)**2).mean(1), p['l_'+name][ix])
    for name in GATED:
        v = gated(d['ridge'], u[name], t)
        assert np.max((v*v).sum(1)) <= .25*H+1.e-9
        assert np.max(np.maximum(v*(v+2*d['ridge']),0.).sum(1)) <= .40*H+1.e-9
        ab = p['ab_'+name][ix]
        tol = 5.e-6 if name == 'wide273' else 1.e-10
        check((v*v).mean(1), ab[:,0], tol)
        check((v*(y-d['ridge'])).mean(1), ab[:,1], tol)
        check(((y-d['ridge']-GAMMA*v)**2).mean(1),
            p['l_ridge'][ix]+GAMMA*(GAMMA*ab[:,0]-2*ab[:,1]), tol)
    # Alter all future measurements. Prefix predictions and the past start decisions must agree.
    for cut in (0,19,64):
        changed = a.copy()
        changed[:,H+cut:] *= -1.
        t2,d2,u2 = proposals(changed,pre,pos)
        check(np.minimum(t,cut),np.minimum(t2,cut),0.)
        for k in ('ridge','history'):
            check(d[k],d2[k])
        for k in DIRECT:
            check(d[k][:,:cut],d2[k][:,:cut])
        for k in GATED:
            check(gated(d['ridge'],u[k],t)[:,:cut], gated(d2['ridge'],u2[k],t2)[:,:cut])


if __name__ == '__main__':
    assert len(bank.GRID)*2 == 288
    direct, controlled = table('independent'), table('controlled')
    assert len(direct) == len(controlled) == 12
    for i in range(3):
        with np.load(HERE/f'rows{i}.npz') as p:
            check_stats(i,p,direct,controlled)
            check_samples(p)
    print('PASS 288-path physics diagnostics on 3 x 4096 rows, sample predictions, budgets and causal checks.')
