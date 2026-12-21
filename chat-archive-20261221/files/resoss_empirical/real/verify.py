"""Offline checks from saved statistics. Requires NumPy, not raw MAT records."""
import csv,json
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def rows(key):
    with (ROOT/f'{key}.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def check(a,b):
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),atol=1e-9,rtol=1e-8)
def run():
    r=json.loads((ROOT/'settings.json').read_text())
    manifest=json.loads((ROOT/'ranges.json').read_text())
    with np.load(ROOT/'statistics.npz') as f:
        trial=f['trial'];gram=f['S'];corr=f['corr'];energy=f['energy'];target=f['target'];starts=f['end']
        assert f['maxdiff']<1.e-8
        check(r['max_prefix_change'],f['maxdiff'])
    assert np.all(np.linalg.eigvalsh(gram)>-1e-7)
    assert sorted(sum(r['splits'].values(),[]))==list(range(1,18))
    assert set(manifest)==set(map(str,range(1,18)))
    for t in range(1,18):
        check(starts[trial==t],6000+4096+4352*np.arange(18))
    train,cal,test=[np.isin(trial,r['splits'][k]) for k in ('train','cal','test')]
    assert train.sum()==cal.sum()==90 and test.sum()==126
    assert not set(trial[test])&{1,9,10,11,12,13,14}
    states=np.array([manifest[str(t)]['info']['state'] for t in trial])
    cls=(abs(corr)>=.95).astype(int)
    base=np.eye(8)[2]
    b=gram[:,2,2]
    caps=rows('caps');table=rows('summary');windows=rows('windows')
    assert len(caps)==6*90 and len(windows)==126*18
    assert len(table)==18*(1+len(set(states[test]))+len(set(trial[test])))
    for m,rec in r['methods'].items():
        params=np.array(rec['weights'])
        check(params.sum(1),1.)
        assert params.min()>=0
        for c,w in enumerate(params):
            mask=train&(cls==c) if m!='pooled' else train
            if not mask.any():mask=train
            G=gram[mask].mean(0)
            if m in ('mixture','pooled'):
                d=(G+1.e-6*np.eye(8))@w
                assert (d-d@w).min()>-1e-8
            if m=='best_single':check(w,np.eye(8)[np.argmin(G.diagonal())])
            if m in ('fir256','fir512','uniform'):
                fixed={'fir256':np.eye(8)[4],'fir512':np.eye(8)[6],'uniform':np.ones(8)/8}
                check(w,fixed[m])
        # Independent bisection of empirical loss on the closed feasible interval.
        lb=np.zeros(cal.sum());ub=np.ones(cal.sum())
        for _ in range(55):
            mid=.5*(lb+ub)
            v=base+mid[:,None]*(params[cls[cal]]-base)
            ok=np.einsum('ni,nij,nj->n',v,gram[cal],v)-b[cal]<=.02
            lb=np.where(ok,mid,lb)
            ub=np.where(ok,ub,mid)
        cell=[x for x in caps if x['method']==m]
        check([x['cap'] for x in cell],lb)
        check([x['trial'] for x in cell],trial[cal])
        check([x['offset'] for x in cell],starts[cal])
        check(rec['scales']['window'],np.sort(lb)[3])
        assert rec['scales']['trial']==0 and rec['scales']['full']==1
        for key,scale in rec['scales'].items():
            u=base+scale*(params[cls]-base)
            s=np.einsum('ni,nij,nj->n',u,gram,u)
            group=[x for x in windows if x['method']==m and x['policy']==key]
            check([x['trial'] for x in group],trial[test])
            check([x['offset'] for x in group],starts[test])
            check([x['loss'] for x in group],s[test])
            check([x['base'] for x in group],b[test])
            check([x['harm'] for x in group],s[test]-b[test]>.02+1e-10)
            for row in table:
                if row['method']!=m or row['policy']!=key:continue
                label=row['group']
                mask=test if label=='all' else ((trial==int(label[1:])) if label.startswith('t') else test&(states==label))
                assert int(row['n'])==mask.sum()
                check(row['gain'],100*(1-s[mask].mean()/b[mask].mean()))
                check(row['loss'],s[mask].mean())
                check(row['harm'],np.mean(s[mask]-b[mask]>.02+1e-10))
                check(row['max_extra'],np.max(s[mask]-b[mask]))
                def legacy(loss):
                    vals=[]
                    for t in set(trial[mask]):
                        i=trial==t
                        vals.append(np.sum(energy[i]*loss[i])/target[i].sum())
                    return np.mean(vals)
                check(row['legacy_gain'],100*(1-legacy(s)/legacy(b)))
                if len(set(trial[mask]))>1:
                    vals=[]
                    for t in set(trial[mask]):
                        i=mask&(trial!=t)
                        vals.append(100*(1-s[i].mean()/b[i].mean()))
                    check([row['leave_low'],row['leave_high']],[min(vals),max(vals)])
    with np.load(ROOT/'extra_stats.npz') as extra:
        all_s=np.concatenate([gram[test],extra['S']])
    diag=rows('diagnostic')
    assert len(diag)==len(all_s)==140
    wm=np.array(r['methods']['mixture']['weights'])
    a=abs(corr[train])
    lo=a[a<.95].max()
    hi=a[a>=.95].min()
    check([z['corr'] for z in diag[:126]],corr[test])
    check([z['trial'] for z in diag[:126]],trial[test])
    check([z['offset'] for z in diag[:126]],starts[test])
    check([z['trial'] for z in diag[126:]],np.repeat(r['splits']['test'],2))
    check([z['offset'] for z in diag[126:]],np.tile([5744,88432],7))
    for z,G in zip(diag,all_s):
        rho=abs(float(z['corr']))
        w=wm[int(rho>=.95)]
        check(z['mixture'],w@G@w)
        check(z['fir512'],G[6,6])
        check(z['fir'],G[2,2])
        assert int(z['abstain'])==int(lo<rho<hi)
        check(z['guard'],G[2,2] if lo<rho<hi else w@G@w)
    print('Verified 17 trials, 306 primary windows, 126 held-out gaps, 14 supplementary windows, convex weights, empirical caps and test summaries.')
if __name__=='__main__':run()
