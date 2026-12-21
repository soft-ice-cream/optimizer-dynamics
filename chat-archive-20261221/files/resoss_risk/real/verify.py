"""Audit paired aggregation and sensitivity from the archived errors. Does not need raw signals."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
with (ROOT/'segments.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
stats=json.loads((ROOT/'metrics.json').read_text())
trials=[1,10,11,12,13,14]
counts=[3,6,6,6,19,19]
methods=['fir','scalar','blend','protected','pick']
assert len(rows)==59*3*5 and stats['max_prefix_change']<1.e-9
for h in ('256','1024','4096'):
    bytrial=[]
    for t,n in zip(trials,counts):
        res={}
        for m in methods:
            block=[v for v in rows if v['history']==h and int(v['trial'])==t and v['method']==m]
            offsets=np.array([int(v['offset']) for v in block])
            np.testing.assert_array_equal(offsets,(6000 if t>=13 else 108000)+4096+4352*np.arange(n))
            x=lambda k:np.array([float(v[k]) for v in block])
            np.testing.assert_allclose(x('error')+x('flip'),2*(x('target')+x('estimate')),rtol=1e-10)
            assert np.all((x('g_safe')>=0)&(x('g_safe')<=x('g'))&(x('g')<=1))
            for key,post in [('error',''),('flip','_flip')]:
                res[m+post]=x(key).sum()/x('target').sum()
        res['weight']=x('g').mean()
        res['conservative']=x('g_safe').mean()
        for k,v in res.items():np.testing.assert_allclose(v,stats[h]['by_trial'][len(bytrial)][k])
        bytrial.append(res)
    for key,sub in [('old_tail',bytrial[:4]),('new_trials',bytrial[4:]),('all_trials',bytrial)]:
        mean={k:np.mean([r[k] for r in sub]) for k in sub[0]}
        for m in ('blend','protected','pick'):mean[m+'_gain']=100*(1-mean[m]/mean['fir'])
        for m in methods:mean[m+'_half']=.5*(mean[m]+mean[m+'_flip'])
        for k,v in mean.items():np.testing.assert_allclose(v,stats[h][key][k],atol=1e-10)
    def loo(m):
        v=np.array([[r['fir'],r[m]] for r in bytrial])
        r=v.sum(0)-v
        gains=100*(1-r[:,1]/r[:,0])
        return np.round([gains.min(),gains.max()],3)
    print('History',h,'leave-one-trial-out gain %:',loo('blend'),loo('protected'))
print('Verified 59 windows, 6 trials, 3 histories and 5 estimators.')
