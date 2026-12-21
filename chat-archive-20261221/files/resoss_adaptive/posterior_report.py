"""Finite posterior risk and calibration by independent retraining, plus numerical consistency."""
from posterior_score import *
from paired_stats import adjust
from scipy.stats import ttest_1samp,binomtest
def aggregate():
    seeds=[];unc=[];run=[];means=[];diff=[]
    for m,u in CASES:
        x=load(outputs(m,u))
        v=get_models(m,u)
        assert int(x['seed'])==seed(m,u)and list(x['names'])==NAMES
        assert x['stat'].shape==(len(NAMES),len(METRICS))
        assert np.isfinite(x['stat']).all() and np.isfinite(x['error']).all()
        assert x['error'][:,4].min()>0.
        assert np.max(abs(x['stat'][:,1]**2-np.diag(x['cov'])))<1.e-8
        w=x['peak']
        run.append(dict(m=m,u=u,base_train=w[0,1],large_train=w[1,1],test=w[2,1],
                  base_peak=w[0,0],large_peak=w[1,0],test_peak=w[2,0]))
        for j,key in enumerate(NAMES):
            a=v.get(key)
            meta=dict(m=m,u=u,key=key,seed=seed(m,u))
            seeds.append(dict(**meta,**dict(zip(METRICS,x['stat'][j]))))
            unc.append(dict(**meta,**dict(zip(CHECK,x['error'][j])),
                   eval_s=x['seconds'][j],fit_s=0. if a is None else float(a['seconds']),
                   n=0 if a is None else int(a['n']),steps=0 if a is None else int(a['steps']),
                   export=0. if a is None else float(a['check']),
                   moment=''if a is None else float(a['target_moment']) if 'target_moment'in a else ''))
    for m in (1,2,3):
        for metric in METRICS:
            def fetch(key):
                g=[t for t in seeds if t['m']==m and t['key']==key]
                assert [t['u']for t in g]==list(range(R))
                return np.array([t[metric]for t in g])
            primary=fetch(METHOD)
            for key in NAMES:
                v=fetch(key)
                z,l,h=ci(v)
                means.append(dict(m=m,key=key,metric=metric,mean=z,low=l,high=h,sd=v.std(ddof=1)))
                if key==METHOD or metric not in ['gain','mse','mae','coverage90','KS']:continue
                d=primary-v
                mid,lo,hi=ci(d)
                npos=int((d>0.).sum());nneg=int((d<0.).sum())
                p=ttest_1samp(d,0.).pvalue if d.std()>1.e-14 else float(abs(mid)<1.e-14)
                sign=binomtest(npos,npos+nneg).pvalue if npos+nneg else 1.
                diff.append(dict(m=m,key=METHOD,other=key,metric=metric,mean=mid,low=lo,high=hi,
                   positive=npos,negative=nneg,p=p,sign=sign,
                   primary=int(metric=='gain'and key in CONTROL),holm=''))
    assert adjust(diff)==27
    return dict(posterior_seeds=seeds,posterior_numerics=unc,posterior_peaks=run,posterior_means=means,
                posterior_comparison=diff)
def report():
    out=aggregate()
    for key,v in out.items():save(key,v)
    rows=[r for r in out['posterior_comparison']if r['primary']]
    for r in rows:
        print(r['m'],r['other'],*[round(float(r[k]),7)for k in ['mean','low','high','positive','holm']])
    print('positive significant',sum(t['holm']<.05 and t['mean']>0 for t in rows))
    print('negative significant',sum(t['holm']<.05 and t['mean']<0 for t in rows))
    nums=out['posterior_numerics']
    print({k:max(t[k] for t in nums) if k!='min_deriv' else min(t[k]for t in nums) for k in CHECK})
if __name__=='__main__':report()
