"""Paired tests on fully independent training and testing replications."""
from replay_plan import *
from period_store import load
from paired_stats import adjust
from scipy.stats import binomtest,ttest_1samp
def scorefile(u,i):return SCORES/f'{u:02d}_{i}.npz'
def summary():
    runs=[];stats=[];pairs=[]
    for i in range(5):
        for u in range(R):
            r=load(scorefile(u,i))
            assert int(r['seed'])==base(u,1 if i==4 else i)
            assert int(r['index'])==i and int(r['u'])==u
            assert np.max(abs(r['matrix'][:,0]-r['loss'].mean(0)))<1.e-9
            Y=r['labels'];logit=r['peek']
            assert np.max(abs(np.logaddexp(0.,np.where(Y[...,None]>0.,-logit,logit)).mean(1)-r['loss'][:64]))<1.e-9
            for k,s in zip(r['methods'],r['matrix']):runs.append(dict(i=i,u=u,key=str(k),**dict(zip(r['names'],s))))
        methods=list(r['methods'])
        for metric in ('loss','auc','acc'):
            def values(key):
                a=[v for v in runs if v['i']==i and v['key']==key]
                assert [v['u']for v in a]==list(range(R))
                return np.array([v[metric]for v in a])
            ref=values('wave')
            for k in methods:
                s=values(k)
                mid,lo,hi=ci(s)
                stats.append(dict(i=i,key=k,metric=metric,mean=mid,lo=lo,hi=hi,sd=s.std(ddof=1)))
                if k=='wave':continue
                v=(s-ref)if metric=='loss' else (ref-s)
                d,l,h=ci(v)
                win=int((v>0.).sum());nz=int((v!=0.).sum())
                p=ttest_1samp(v,0.).pvalue if v.std()>1.e-14 else float(abs(d)<1.e-14)
                q=binomtest(win,nz).pvalue if nz else 1.
                main=int(metric=='loss' and k not in ('vector','mmse'))
                pairs.append(dict(i=i,key='wave',other=k,metric=metric,delta=d,lo=l,hi=h,wins=win,nz=nz,
                                 p=p,sign=q,primary=main,holm='',holm_sign=''))
    assert adjust(pairs)==31
    sig=[dict(r,p=r['sign'])for r in pairs]
    assert adjust(sig)==31
    for a,b in zip(pairs,sig):a['holm_sign']=b['holm']
    save('replay_runs',runs);save('replay_means',stats);save('replay_comparison',pairs)
    for r in pairs:
        if r['primary']:
            print(r['i'],r['other'],*[round(float(r[k]),6) for k in ('delta','lo','hi','wins','holm')])
    for key in ('holm','holm_sign'):
        print(key,'better/worse',*[sum(r['primary'] and r[key]<.05 and a*r['delta']>0. for r in pairs)for a in (1.,-1.)])
    return runs,stats,pairs
if __name__=='__main__':summary()
