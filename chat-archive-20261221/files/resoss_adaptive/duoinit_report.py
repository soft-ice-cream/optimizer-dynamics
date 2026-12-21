"""Block-level uncertainty for the independent no-network score study."""
from common import np,table,save
from scipy.stats import t as student,binomtest
from scipy.linalg import eigvalsh
from duoinit_study import REPS,N,TAU,CASES,seed
CORE=('score','posterior_H','posterior_M','gradient_H','gradient_M')
def paired(v):
    assert len(v)==REPS
    avg=v.mean()
    se=v.std(ddof=1)/np.sqrt(REPS)
    h=student.ppf(.975,REPS-1)*se
    pos=int(np.sum(v>0.))
    n=int(np.sum(v!=0.))
    return dict(mean=avg,lo=avg-h,hi=avg+h,se=se,plus=pos,
                p=2.*student.sf(abs(avg)/se,REPS-1) if se>0. else float(avg==0.),
                sign=binomtest(pos,n).pvalue if n else 1.)
def holm(rows,key='p',name='holm'):
    order=np.argsort([q[key]for q in rows])
    prec=0.
    for j,k in enumerate(order):
        prec=max(prec,min(1.,(len(rows)-j)*rows[k][key]))
        rows[k][name]=prec
def fieller(a,b):
    aa,ab,bb=np.cov(np.stack([a,b]))[np.triu_indices(2)]*student.ppf(.975,REPS-1)**2/REPS
    den=a.mean()**2-aa
    num=a.mean()*b.mean()-ab
    rest=b.mean()**2-bb
    if den<=0.:return -np.inf,np.inf
    d=np.sqrt(max(0.,num*num-den*rest))
    return (num-d)/den,(num+d)/den
def matrix(get,tag,mode):
    def f(name):return get(tag+'_'+name+'_'+mode)
    xy=f('sum')-f('difference')
    return np.stack([f('gain1'),xy,xy,f('gain2')],1).reshape(-1,2,2)
def report(total=2):
    raw=[x for j in range(total)for x in table('duoinit_study_'+str(j))]
    record={(int(r['m']),int(r['i']),int(r['u'])):r for r in raw}
    assert set(record)==set(CASES) and len(record)==len(raw)
    for c,x in record.items():
        assert int(x['seed'])==seed(*c)and int(x['n'])==N
        assert all(np.isfinite(float(v))for v in x.values())
    fields=list(raw[0])
    comparisons=[k[:-5]for k in fields if k.endswith('_base')]
    tests=[k for k in fields if k.startswith(('weak_','bad_real_','bad_direct_','bad_gap_'))]
    moments=[];probes=[];matrix_rows=[];extra=[]
    for i,tau in enumerate(TAU):
        for m in (1,2,3):
            info=dict(i=i,tau=tau,m=m)
            block=[record[m,i,j]for j in range(REPS)]
            def get(key):return np.array([float(x[key])for x in block])
            for metric in comparisons:
                base=get(metric+'_base')
                moved=get(metric+'_moved')
                den=get(metric+'_shift')
                lo,hi=fieller(base,moved)
                trace=(base.mean()+den.mean()-moved.mean())/2.
                alpha=trace/den.mean()
                moments.append(dict(**info,metric=metric,base=base.mean(),moved=moved.mean(),ratio=moved.mean()/base.mean(),
                        ratio_lo=lo,ratio_hi=hi,lambda_star=alpha,main=int(metric in CORE),**paired(base-moved)))
            for metric in tests:
                family='weak' if metric.startswith('weak_')else '_'.join(metric.split('_')[:2])
                expected=get(metric.replace('bad_direct_','bad_exact_')).mean() if family=='bad_direct'else 0.
                probes.append(dict(**info,metric=metric,family=family,expected=expected,**paired(get(metric))))
            for k in ('score','posterior_H'):
                a=matrix(get,k,'base')
                b=matrix(get,k,'moved')
                A=a.mean(0)
                B=b.mean(0)
                lam=eigvalsh(B,A)
                delta=A-B
                se=(a-b).std(0,ddof=1)/np.sqrt(REPS)
                c=student.ppf(1.-.025/(12*2*3),REPS-1)
                lower=np.linalg.eigvalsh(delta).min()-c*np.linalg.norm(se,'fro')
                matrix_rows.append(dict(**info,metric=k,ratio_min=lam[0],ratio_max=lam[1],
                             lambda_min=np.linalg.eigvalsh(delta).min(),simult_lower=lower,
                             diff11=delta[0,0],diff12=delta[0,1],diff22=delta[1,1],
                             se11=se[0,0],se12=se[0,1],se22=se[1,1]))
            remain=[k for k in fields if k not in ('i','u','m','n','seed','tau')
                    and not k.endswith(('_base','_shift','_moved')) and k not in tests]
            extra.append(dict(**info,**{k:get(k).mean()for k in remain}))
    for j in (0,1):
        part=[z for z in moments if z['main']==j]
        if j:assert len(part)==60
        holm(part);holm(part,'sign','holm_sign')
    for fam in ('weak','bad_direct','bad_gap','bad_real'):
        part=[v for v in probes if v['family']==fam]
        holm(part);holm(part,'sign','holm_sign')
        sig=[v for v in part if v['holm']<.05]
        print(fam,'scores',len(part),'significant',len(sig),'smallest Holm',min(v['holm']for v in part))
    for metric in comparisons:
        t=[z for z in moments if z['metric']==metric]
        print(metric,'range',round(min(v['ratio']for v in t),4),round(max(v['ratio']for v in t),4),
              'wins/losses',*[sum(z['holm']<.05 and sg*z['mean']>0. for z in t)for sg in (1,-1)])
    for metric in ('score','posterior_H'):
        v=[x for x in matrix_rows if x['metric']==metric]
        print(metric,'max generalized ratio',max(x['ratio_max']for x in v),'positive simultaneous lower',sum(x['simult_lower']>0 for x in v))
    for k,d in [('comparisons',moments),('probes',probes),('matrix',matrix_rows),('summary',extra)]:
        save('duoinit_'+k,d)
if __name__=='__main__':report()
