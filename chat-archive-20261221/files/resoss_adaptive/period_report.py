"""Independent train/test repetitions, not individual segments, are the comparison units."""
from period_plan import *
from scipy.stats import rankdata,ttest_1samp,binomtest
from paired_stats import adjust
PRIMARY=['local','auc_signed','auc_mixed']
def auc(neg,pos):
    a=rankdata(np.concatenate([neg,pos]),axis=0,method='average')
    n=len(pos)
    return (a[len(neg):].sum(0)-n*(n+1)*.5)/(len(neg)*n)
def summarize(m,u,values):
    assert np.all(values['names']==ALL)
    assert int(values['seed'])==seed(m,u)
    x=values['null'];y=values['alt'];c=values['cal']
    assert x.shape==y.shape==(TEST,len(ALL),4)
    assert c.shape==(CAL,len(ALL),4)
    assert np.isfinite(c).all() and np.isfinite(x).all() and np.isfinite(y).all()
    assert (CAL+1)%20==0
    high=(CAL+1)//20
    cutoff=np.sort(c,axis=0)[-high]
    fpr=(x>cutoff).mean(0);power=(y>cutoff).mean(0)
    area=auc(x,y)
    rows=[]
    for i,name in enumerate(ALL):
        fields=dict(m=m,u=u,seed=seed(m,u),name=name)
        if 'risk'in values:
            r=-values['risk'][i]
            fields.update(local=r.mean(),signed_gain=r[0],mixed_gain=r[1])
        for j,key in enumerate(('signed','mixed','joint','saturated')):
            fields.update({'auc_'+key:area[i,j],'fpr_'+key:fpr[i,j],'power_'+key:power[i,j]})
        rows.append(fields)
    return rows
def compare(rows):
    av=[];diff=[]
    for m in (1,2,3):
        v=[q for q in rows if int(q['m'])==m]
        def fetch(k,f):
            a=[t for t in v if t['name']==k]
            assert [int(x['u'])for x in a]==list(range(REPS))
            x=np.array([float(t[f])for t in a])
            assert np.isfinite(x).all()
            return x
        for metric in list(rows[0])[4:]:
            main=fetch(MAIN,metric)
            for key in ALL:
                a=fetch(key,metric)
                mu,l,h=ci(a)
                av.append(dict(m=m,metric=metric,name=key,mean=mu,low=l,high=h,sd=a.std(ddof=1)))
                if key==MAIN:continue
                change=main-a
                z,lo,hi=ci(change)
                win=int((change>0.).sum());loss=int((change<0.).sum())
                p=ttest_1samp(change,0.).pvalue if change.std()>1.e-14 else float(abs(z)<1.e-14)
                sign=binomtest(win,win+loss).pvalue if win+loss>0 else 1.
                direct=metric in PRIMARY and key in BASE
                diff.append(dict(m=m,metric=metric,name=MAIN,other=key,delta=z,low=lo,high=hi,
                    wins=win,losses=loss,p=p,sign=sign,primary=int(direct),holm=''))
    assert adjust(diff)==45
    return av,diff
def compute():
    rows=[];runs=[];performance=[]
    for m,u in CASES:
        w=load(scorefile(m,u))
        assert 'risk'in w
        rows.extend(summarize(m,u,w))
        runs.append(dict(m=m,u=u,seed=seed(m,u),records=int(w['records']),positive_signs=int(w['sign_count']),
                         seconds=float(w['time_physical'])))
        weights=load(modelfile(m,u))
        for name in NEURAL:
            z=weights[name]
            performance.append(dict(m=m,u=u,name=name,torch=str(weights['torch']),seconds=float(z['fit_time']),
                   device=str(z['device']),count=int(z['count']),error=float(z['check'])))
    measure,delta=compare(rows)
    return dict(period_seeds=rows,period_means=measure,period_comparison=delta,period_runtime=runs,period_fit=performance)
def report():
    out=compute()
    for name,rows in out.items():save(name,rows)
    print('test records',sum(r['records']for r in out['period_runtime']))
    print('primary comparisons')
    for row in out['period_comparison']:
        if row['primary']:
            print(row['m'],row['metric'],row['other'],*[round(row[k],6)for k in ('delta','low','high','holm')])
if __name__=='__main__':report()
