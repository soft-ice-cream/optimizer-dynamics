"""Hold out a whole resonance order and multiple windows from network fitting."""
from common import np,ROOT,time,save,table,ci,sys
from scipy.stats import ttest_1samp,binomtest
from paired_stats import adjust
from ends_geo_dev import DESIGN
from ends_geo_bound import reward
from ends_geo_pf_certificate import quality
import ends_geo_slots_transfer as learner
import ends_geo_slots_dev as previous
from ends_geo_pf_neural import configure

BASE=tuple(t for t in DESIGN if t[0]!=2)
HELD=tuple(t for t in DESIGN if t[0]==2)+(
    (3,12,.15),(3,12,3.),(1,24,.2),(1,24,2.),
    (2,24,.2),(2,24,2.),(2,72,.3),(2,12,12.))
N,NT,REPS=512,768,24
STATIC=('skip','cheap1','cheap','analytic11','local')
NETWORK=('rawmean','raw','fishmean','flat','fish')
KEYS=STATIC+NETWORK+('target',)
PAIRS=(('fish','raw'),('fish','flat'),('fish','fishmean'),('raw','rawmean'),
       ('fish','skip'),('fish','cheap1'),('fish','cheap'),('fish','analytic11'),
       ('fish','local'),('fish','target'),('raw','skip'),('raw','cheap'),
       ('target','skip'),('analytic11','skip'))
QUALITY=(('fish','raw'),('fish','skip'),('fish','cheap'),('fish','target'))
PRIMARY=tuple(a+'_vs_'+b for a,b in PAIRS)
SECONDARY=tuple(k+'_'+a+'_vs_'+b for a,b in QUALITY for k in ('auc','accuracy','brier'))
DIAG=tuple('diag_'+k for k in KEYS)

def train(u,seed,n,dev):
    t0=time.perf_counter()
    pool=learner.pool([learner.data(v,n,seed+100*i)for i,v in enumerate(BASE)])
    cost=dict(source=time.perf_counter()-t0)
    models={}
    for k in NETWORK:
        method='mean' if k.endswith('mean')else 'precision'
        kind=k[:-4]if method=='mean'else k
        start=time.perf_counter()
        models[k]=learner.train(pool,kind,seed+1530,method=method,steps=10 if dev else 120)
        cost['fit_'+k]=time.perf_counter()-start
        cost['export_'+k]=models[k]['export']
    if u==0 and not dev:
        np.savez_compressed(ROOT/'ends_geo_slots_transfer_student.npz',**models['fish'])
    return models,cost

def evaluate(i,u,models,cost,seed,n,nt,dev):
    m,K,c=HELD[i];tau=c/K
    start=time.perf_counter()
    fold=learner.data(HELD[i],n,seed)
    t0=time.perf_counter()
    target=learner.train(fold,'fish',seed+4,steps=10 if dev else 120)
    t1=time.perf_counter()
    te=learner.data(HELD[i],nt,seed+20,testing=True)
    t2=time.perf_counter()
    scores={}
    out=dict(i=i,m=m,K=K,c=c,u=u,n=n,nt=nt,seed=seed,
             targetdata=t0-start,fit_target=t1-t0,export_target=target['export'],
             testdata=t2-t1,**cost)
    for j in np.random.default_rng(seed+30).permutation(len(KEYS)):
        key=KEYS[j]
        t0=time.perf_counter()
        if key in STATIC:pred=previous.baseline(key,te)
        else:pred=learner.deploy(te['y'],m,tau,target if key=='target'else models[key])
        out['us_'+key]=(time.perf_counter()-t0)*1.e6/nt
        scores[key]=pred
    r=te['smooth'];h=te['hard']
    for key in KEYS:
        f=scores[key]
        out['gain_'+key]=reward(f,r).mean()
        out['hard_'+key]=reward(f,h).mean()
        out['diag_'+key]=np.mean((r-h)*f)
        out['peak_'+key]=np.max(abs(f))
        for metric,x in quality(f,r).items():out[metric+'_'+key]=x.mean()
    for a,b in PAIRS:
        key=a+'_vs_'+b
        out[key]=out['gain_'+a]-out['gain_'+b]
        out['hard_'+key]=out['hard_'+a]-out['hard_'+b]
    for a,b in QUALITY:
        for name in ('auc','accuracy','brier'):
            k=name+'_'
            out[k+a+'_vs_'+b]=(out[k+a]-out[k+b])*(-1. if name=='brier'else 1.)
    if not dev and u==0:
        exported=learner.net.load(ROOT/'ends_geo_slots_transfer_student.npz')
        err=learner.deploy(te['y'],m,tau,exported)-scores['fish']
        assert np.max(abs(err))<1.e-10
    if not np.isfinite(list(out.values())).all():raise ArithmeticError('Invalid transfer study row.')
    return out

def run(*ids,dev=False):
    n=32 if dev else N
    nt=20 if dev else NT
    for u in ids or range(1 if dev else REPS):
        seed=3012010000 if dev else 3012100000+10000*u
        tic=time.perf_counter()
        models,cost=train(u,seed,n,dev)
        rows=[evaluate(i,u,models,cost,seed+2000+100*i,n,nt,dev)for i in range(len(HELD))]
        save('ends_geo_slots_transfer_dev' if dev else f'ends_geo_slots_transfer_{u}',rows)
        print('transfer',u,round(time.perf_counter()-tic,1),
              *['%.3g'%v['fish_vs_skip']for v in rows[:4]],flush=True)
    if not dev and not ids:report()

def report():
    assert len(BASE)==12 and len(HELD)==14 and not(set(BASE)&set(HELD))
    raw=[table(f'ends_geo_slots_transfer_{u}')for u in range(REPS)]
    assert all(len(q)==len(HELD)for q in raw)
    seeds=set()
    def keep(seed):
        assert seed not in seeds
        seeds.add(seed)
    for u in range(REPS):
        seed=3012100000+10000*u
        for i in range(len(BASE)):
            for off in (0,1):keep(seed+100*i+off)
        for off in (1530,1531):keep(seed+off)
    estimates=[];tests=[]
    families=dict(primary=PRIMARY,quality=SECONDARY,diagnostic=DIAG)
    assert len(set(sum(families.values(),())))==sum(map(len,families.values()))
    for i,(m,K,c)in enumerate(HELD):
        rows=[q[i]for q in raw]
        for u,q in enumerate(rows):
            seed=3012100000+10000*u+2000+100*i
            assert (int(q['i']),int(q['m']),int(q['K']),float(q['c']),int(q['u']))==(i,m,K,c,u)
            assert int(q['n'])==N and int(q['nt'])==NT and int(q['seed'])==seed
            for off in (0,1,4,5,20,21,30):keep(seed+off)
            assert all(float(q['export_'+k])<1.e-5 for k in NETWORK+('target',))
        for key in list(rows[0])[8:]:
            v=np.array([float(q[key])for q in rows])
            assert np.isfinite(v).all()
            mu,l,h=ci(v)
            item=dict(i=i,m=m,K=K,c=c,key=key,mean=mu,se=v.std(ddof=1)/np.sqrt(len(v)),
                      lo=l,hi=h,n=len(v),positive=int(np.sum(v>0.)),negative=int(np.sum(v<0.)),
                      median=np.median(v))
            estimates.append(item)
            for family,keys in families.items():
                if key not in keys:continue
                p=ttest_1samp(v,0.).pvalue if np.ptp(v)>0. else 1.
                n=item['positive']+item['negative']
                ps=binomtest(item['positive'],n).pvalue if n else 1.
                tests.append(dict(**item,p=p,primary=1,holm=0.,psign=ps,holmsign=0.,family=family))
    totals=[]
    for family,keys in families.items():
        q=[x for x in tests if x['family']==family]
        assert adjust(q)==len(keys)*len(HELD)
        signs=[dict(p=x['psign'],primary=1,holm=0.)for x in q]
        assert adjust(signs)==len(q)
        for x,s in zip(q,signs):x['holmsign']=s['holm']
        for key in keys:
            d=[x for x in q if x['key']==key and x['holm']<.05]
            z=[x for x in q if x['key']==key and x['holmsign']<.05]
            row=dict(family=family,key=key,positive=sum(x['mean']>0 for x in d),
                     negative=sum(x['mean']<0 for x in d),null=len(HELD)-len(d),
                     signpositive=sum(x['positive']>x['negative']for x in z),
                     signnegative=sum(x['positive']<x['negative']for x in z),signnull=len(HELD)-len(z))
            print(*row.values())
            totals.append(row)
    save('ends_geo_slots_transfer_estimates',estimates)
    save('ends_geo_slots_transfer_tests',tests)
    save('ends_geo_slots_transfer_totals',totals)

if __name__=='__main__':
    if sys.argv[1]=='report':report()
    elif sys.argv[1]in ('run','dev'):
        configure()
        run(*map(int,sys.argv[2:]),dev=sys.argv[1]=='dev')
    else:raise ValueError('Use run, dev or report.')
