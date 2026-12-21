"""Independent frozen-mixture neural learning, reporting original and transferred directions."""
from common import np,time,save,table,ci,sys
from scipy.stats import ttest_1samp,binomtest
from paired_stats import adjust
from ends_geo_dev import DESIGN
import ends_geo_slots_frozen_learn as learn
from ends_geo_pf_neural import configure

N,TEST,REPS=2048,1024,24
PRIMARY=tuple(a+'_vs_'+b for a,b in learn.PAIRS)
TRANSFER=tuple('other_'+q for q in PRIMARY)

def run(*indices):
    for i in indices or range(len(DESIGN)):
        tic=time.perf_counter()
        rows=[]
        for u in range(REPS):
            seed=3009200000+10000*i+100*u
            rows.append(learn.trial(i,u,seed,N,TEST,check=True))
            if (u+1)%4==0:save(f'ends_geo_slots_frozen_learn_{i}',rows)
        avg=lambda k:np.mean([x[k]for x in rows])
        print('frozen-learn',i,*DESIGN[i],round(time.perf_counter()-tic,1),
              *['%.5g'%(avg('mse_'+k)/avg('information'))for k in learn.ALL],flush=True)
    if not indices:report()

def report():
    estimates=[];tests=[];seeds=set()
    for i,(m,K,c)in enumerate(DESIGN):
        d=table(f'ends_geo_slots_frozen_learn_{i}')
        assert len(d)==REPS
        for j,q in enumerate(d):
            assert (int(q['i']),int(q['m']),int(q['K']),float(q['c']),int(q['u']))==(i,m,K,c,j)
            seed=3009200000+10000*i+100*j
            assert int(q['seed'])==seed and int(q['n'])==N and int(q['ntest'])==TEST
            assert float(q['verification'])<1.e-8
            for off in (0,1,4,5,6,7):
                assert seed+off not in seeds
                seeds.add(seed+off)
        info=np.mean([float(q['information'])for q in d])
        alt=np.mean([float(q['alt_info'])for q in d])
        for key in list(d[0])[8:]:
            v=np.array([float(q[key])for q in d])
            assert np.isfinite(v).all()
            a,l,h=ci(v)
            value=a/(alt if key.startswith(('alt_','other_'))else info)
            item=dict(i=i,m=m,K=K,c=c,key=key,mean=a,se=v.std(ddof=1)/np.sqrt(len(v)),
                  lo=l,hi=h,max=np.max(v),min=np.min(v),positive=int(np.sum(v>0.)),
                  negative=int(np.sum(v<0.)),fraction=value,median=np.median(v))
            estimates.append(item)
            if key in PRIMARY+TRANSFER:
                p=ttest_1samp(v,0.).pvalue if np.ptp(v)>0. else 1.
                n=int(np.sum(v!=0.))
                q=binomtest(int(np.sum(v>0.)),n).pvalue if n else 1.
                tests.append(dict(**item,p=p,primary=1,holm=0.,psign=q,holmsign=0.,
                                  family='primary'if key in PRIMARY else 'transfer'))
    totals=[]
    for name,keys in (('primary',PRIMARY),('transfer',TRANSFER)):
        rows=[q for q in tests if q['family']==name]
        assert adjust(rows)==len(keys)*len(DESIGN)
        signs=[dict(p=v['psign'],primary=1,holm=0.)for v in rows]
        assert adjust(signs)==len(rows)
        for q,v in zip(rows,signs):q['holmsign']=v['holm']
        for key in keys:
            a=[q for q in rows if q['key']==key and q['holm']<.05]
            z=[q for q in rows if q['key']==key and q['holmsign']<.05]
            row=dict(family=name,key=key,positive=sum(q['mean']>0 for q in a),
                     negative=sum(q['mean']<0 for q in a),null=len(DESIGN)-len(a),
                     signpositive=sum(q['positive']>q['negative']for q in z),
                     signnegative=sum(q['positive']<q['negative']for q in z),signnull=len(DESIGN)-len(z))
            print(*row.values())
            totals.append(row)
    save('ends_geo_slots_frozen_learn_estimates',estimates)
    save('ends_geo_slots_frozen_learn_tests',tests)
    save('ends_geo_slots_frozen_learn_totals',totals)

if __name__=='__main__':
    if sys.argv[1]=='run':
        configure()
        run(*map(int,sys.argv[2:]))
    elif sys.argv[1]=='report':report()
    else:raise ValueError('Use run or report.')
