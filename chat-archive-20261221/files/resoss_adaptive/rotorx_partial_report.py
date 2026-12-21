"""Reproduce tests of covariance updates after projecting out nuisance models."""
from rotorx_rate_report import *
NAMES=tuple(f'{kind}_{level}'for kind in ('brown','jitter')for level in ('marginal','cross','adjust'))
def report_partial(tag):
    rows=[];records=[];means=[]
    for m in (2,3,4):
        d=load(SAVE/f'partial_{tag}_{m}.npz')
        ids=d['ids'];g=np.unique(ids)
        assert np.array_equal(d['grid'],GAPS[tag])and int(d['order'])==m
        assert len(g)==(12 if tag in SUBSET else 24)
        assert len(d['records'])==len(np.unique(d['records']))==50*len(g)
        def summary(name):
            q=d[name]if name.startswith('risk_')else d[name][None,:,None]
            return unit_means(ids,q)[1].mean((0,2))
        for k in NAMES:
            for name in ('with','without'):
                risk=summary('risk_'+k+'_'+name)
                key=k+'_'+name
                means.append(dict(m=m,key=key,mean=risk.mean()))
                for group,v in zip(g,risk):records.append(dict(m=m,key=key,group=group,mean=v))
            a=summary('risk_'+k+'_with');b=summary('risk_'+k+'_without')
            delta=b-a
            raw=summary('delta_'+k)
            residual=summary('residue_'+k);energy=summary('energy_'+k)
            inner=summary('slope_'+k)
            lo,hi=confidence(delta)
            rows.append(dict(m=m,key=k+'_with',other=k+'_without',mean=a.mean(),alt=b.mean(),
                     delta=delta.mean(),percent=100.*delta.mean()/b.mean(),lo=lo,hi=hi,wins=(delta>0.).sum(),
                     units=len(g),p=exact(delta),holm='',**boot(g,delta),raw=raw.mean(),
                     ratio=residual.mean()/energy.mean(),inner=inner.mean(),raw_wins=(raw>0.).sum(),
                     slope_wins=(inner>0.).sum()))
    holm(rows)
    assert len(rows)==18
    for key,data in [('means',means),('comparisons',rows),('groups',records)]:write(f'partial_{tag}_{key}',data)
    print(tag,'wins',sum(r['delta']>0 and r['holm']<.05 for r in rows),
                  'losses',sum(r['delta']<0 and r['holm']<.05 for r in rows))
if __name__=='__main__':
    for tag in GAPS:report_partial(tag)
