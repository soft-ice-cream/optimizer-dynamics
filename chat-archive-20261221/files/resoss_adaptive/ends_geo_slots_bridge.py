"""Paired confirmation of nuisance-node and matrix students on the exact MLP folds.

After completing the original MLP evaluation, reconstruct its measurements
from the saved seed in memory, check every feature and run the added study.
For replay without regenerating the MLP fits use run_again().
"""
from common import np,time,sys,save,table,ci
from scipy.stats import ttest_1samp,binomtest
from paired_stats import adjust
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from ends_geo_dev import DESIGN
from ends_geo_bound import reward
from ends_geo_pf_certificate import quality
import ends_geo_slots_dev as methods
import ends_geo_slots_student as student
import ends_geo_pf_neural as neural

BASES=('cheap1','cheap','analytic11','analytic12','analytic22')
MODELS=('mean','precision','direct_hard','direct_smooth','direct_local',
        'joint_hard','joint_smooth','joint_mean_smooth',
        'matrix','matrix_norm','matrix_norm_smooth','matrix_direct_smooth')
ORIGINAL={'orig_hard':'hard','orig_smooth':'smooth','orig_local':'local','orig_pair':'pair',
          'skip':'skip','ref':'ref','local':'integral_local','implicit':'integral_implicit'}
PAIRS=(('precision','mean'),('precision','skip'),('precision','analytic11'),
       ('direct_smooth','direct_hard'),('direct_smooth','orig_smooth'),
       ('joint_smooth','joint_hard'),('joint_smooth','direct_smooth'),
       ('joint_smooth','joint_mean_smooth'),('joint_smooth','orig_smooth'),
       ('joint_smooth','orig_local'),('joint_smooth','direct_local'),
       ('joint_smooth','orig_pair'),('joint_smooth','cheap'),
       ('joint_smooth','local'),('joint_smooth','skip'),('joint_smooth','analytic11'),
       ('matrix_norm','matrix'),('matrix_norm','precision'),('matrix_norm_smooth','matrix_norm'),
       ('matrix_norm_smooth','matrix_direct_smooth'),('matrix_norm_smooth','joint_smooth'),
       ('matrix_norm_smooth','orig_smooth'),('matrix_norm_smooth','cheap'),
       ('analytic11','skip'),('analytic11','cheap'),('analytic22','cheap'),('analytic22','local'))
CLASSES=(('joint_smooth','orig_smooth'),('joint_smooth','cheap'),
         ('joint_smooth','joint_hard'),('matrix_norm_smooth','orig_smooth'),
         ('matrix_norm_smooth','cheap'),('analytic11','cheap'))
PRIMARY=tuple(a+'_vs_'+b for a,b in PAIRS)
QUALITY=tuple(k+'_'+a+'_vs_'+b for a,b in CLASSES for k in neural.METRICS)
DIAG=tuple('diag_'+a for a in BASES+MODELS)

def restore(i,seed,x,sign,smooth,teacher=None):
    m,K,c=DESIGN[i];tau=c/K
    n=len(sign)
    d=draws(n,K,m,seed)
    verify=np.where(np.random.default_rng(seed+1).random(n)<.5,1.,-1.)
    assert np.array_equal(sign,verify)
    y=simulate(d,m,AMP*verify,tau)[0]
    check=neural.extract(y,m,tau)
    err=max(np.max(abs(check[k]-x[k]))for k in x)
    assert err<1.e-9
    q=dict(m=m,K=K,c=c,tau=tau,y=y,error=err)
    if teacher is not None:
        # Only static parameters are needed by the moment labels. Encode
        # the shared-clock flag using the same full-record test as tensor.truth.
        z=[None]*10
        for k in (2,3,5,6):z[k]=d[k]
        z[8]=np.zeros((n,1,2,1))
        z[8][:,0,1,0]=np.any(d[8][:,:,0,:]!=d[8][:,:,1,:],axis=(1,2))
        q.update(d=tuple(z),teacher=teacher,smooth=smooth,hard=sign)
    return q

def extra(i,u,row,receipt):
    m,K,c=DESIGN[i];b=AMP*c/np.sqrt(K)
    x,y,r,teacher,a,hard,test=receipt
    seed=int(row['seed']);n=len(y);ntest=len(hard)
    tr=restore(i,seed,x,y,r,teacher)
    te=restore(i,seed+20,a,hard,test)
    out=dict(i=i,m=m,K=K,c=c,u=u,seed=seed,n=n,ntest=ntest,
             trainerr=tr['error'],testerr=te['error'])
    for key,old in ORIGINAL.items():
        for field in ('gain','hardgain',*neural.METRICS):
            out[field+'_'+key]=float(row[field+'_'+old])
    skip=a['mixed']*b
    check=abs(out['gain_skip']-np.mean(reward(skip,test)))
    assert check<1.e-9
    out['gainerr']=check
    def record(key,f,fit,t0):
        out['deployus_'+key]=(time.perf_counter()-t0)*1.e6/ntest
        out['fitsec_'+key]=fit
        out['gain_'+key]=reward(f,test).mean()
        out['hardgain_'+key]=reward(f,hard).mean()
        out['peak_'+key]=np.max(abs(f))
        out['diag_'+key]=np.mean((test-hard)*(f-skip))
        for metric,t in quality(f,test).items():out[metric+'_'+key]=t.mean()
    k=u%len(BASES)
    for name in BASES[k:]+BASES[:k]:
        start=time.perf_counter()
        p=methods.baseline(name,te)
        record(name,p,0.,start)
    package={}
    k=u%len(MODELS)
    for name in MODELS[k:]+MODELS[:k]:
        start=time.perf_counter()
        model=methods.train(name,tr,seed+4)
        t0=time.perf_counter()
        p=methods.predict(name,model,te)
        record(name,p,t0-start,t0)
        out['export_'+name]=float(model['export'])
        if u==0 and seed==3048000000+i*100000 and name in student.KEYS:
            package[name]=model
    if package:student.pack(i,seed,package)
    for left,right in PAIRS:
        out[left+'_vs_'+right]=out['gain_'+left]-out['gain_'+right]
        out['hard_'+left+'_vs_'+right]=out['hardgain_'+left]-out['hardgain_'+right]
    for left,right in CLASSES:
        for metric in neural.METRICS:
            sign=-1. if metric=='brier'else 1.
            out[metric+'_'+left+'_vs_'+right]=sign*(out[metric+'_'+left]-out[metric+'_'+right])
    if not np.isfinite(list(out.values())).all():raise ArithmeticError('Invalid paired measurements.')
    return out

def check():
    rows=[]
    for i in (0,3,9,12):
        start=time.perf_counter()
        got=[]
        row=neural.replicate(i,0,dev=True,small=True,receipt=got)
        z=extra(i,0,row,got[0])
        rows.append(z)
        print('combined check',i,round(time.perf_counter()-start,1),
              *[float('%.4g'%z[k])for k in ('trainerr','testerr','gainerr','gain_joint_smooth')],flush=True)
    save('ends_geo_slots_bridge_check',rows)

def run(*indices,replay=False):
    for i in indices or range(len(DESIGN)):
        tic=time.perf_counter();old=[];new=[]
        if replay:
            old=table(f'ends_geo_pf_neural_{i}')
            assert len(old)==neural.REPS
        for u in range(neural.REPS):
            if replay:
                assert (int(old[u]['i']),int(old[u]['u']))==(i,u)
                seed=int(old[u]['seed'])
                x,_,t,_,_=neural.records(i,seed,max(neural.NS),True)
                a,_,q,h,_=neural.records(i,seed+20,neural.NTEST,False)
                receipt=x,t['hard'],t['smooth'],t['local'],a,h,q
            else:
                got=[]
                old.append(neural.replicate(i,u,receipt=got))
                receipt=got[0]
            new.append(extra(i,u,old[u],receipt))
            if (u+1)%4==0:
                if not replay:save(f'ends_geo_pf_neural_{i}',old)
                save(f'ends_geo_slots_bridge_{i}',new)
                if (u+1)%8==0:
                    print('combined',i,u+1,round(time.perf_counter()-tic,1),flush=True)
        def stat(key):
            v=np.array([float(x[key])for x in new])
            return '%.4g/%.2g'%(v.mean(),v.std(ddof=1)/np.sqrt(len(v)))
        print('done',i,*DESIGN[i],round(time.perf_counter()-tic,1),
              *[stat(k)for k in ('gain_orig_smooth','joint_smooth_vs_orig_smooth',
                                 'joint_smooth_vs_cheap','matrix_norm_smooth_vs_orig_smooth',
                                 'precision_vs_mean','analytic11_vs_cheap')],flush=True)
    if not indices:
        neural.report()
        report()

def run_again(*indices):
    run(*indices,replay=True)

def report():
    estimates=[];tests=[];totals=[];seeds=set()
    families=dict(primary=PRIMARY,quality=QUALITY,diagnostic=DIAG)
    assert len(set(sum(families.values(),())))==sum(map(len,families.values()))
    for i,(m,K,c)in enumerate(DESIGN):
        rows=table(f'ends_geo_slots_bridge_{i}')
        old=table(f'ends_geo_pf_neural_{i}')
        assert len(rows)==len(old)==neural.REPS
        for j,q in enumerate(rows):
            assert (int(q['i']),int(q['m']),int(q['K']),float(q['c']),int(q['u']))==(i,m,K,c,j)
            assert int(q['n'])==max(neural.NS) and int(q['ntest'])==neural.NTEST
            assert max(float(q[k])for k in ('trainerr','testerr','gainerr'))<1.e-9
            seed=3048000000+100000*i+100*j
            assert int(q['seed'])==int(old[j]['seed'])==seed and seed not in seeds
            seeds.add(seed)
            for k,v in ORIGINAL.items():
                assert float(q['gain_'+k])==float(old[j]['gain_'+v])
        for key in list(rows[0])[8:]:
            v=np.array([float(q[key])for q in rows])
            assert np.isfinite(v).all()
            if key.startswith('export_'):assert np.max(v)<1.e-5
            a,l,h=ci(v)
            item=dict(i=i,m=m,K=K,c=c,key=key,mean=a,se=v.std(ddof=1)/np.sqrt(len(v)),
                     lo=l,hi=h,n=len(v),positive=int(np.sum(v>0.)),negative=int(np.sum(v<0.)),
                     median=np.median(v))
            estimates.append(item)
            for family,keys in families.items():
                if key not in keys:continue
                p=ttest_1samp(v,0.).pvalue if np.ptp(v)>0. else 1.
                n=int(np.sum(v!=0.))
                ps=binomtest(item['positive'],n).pvalue if n else 1.
                tests.append(dict(**item,p=p,primary=1,holm=0.,psign=ps,holmsign=0.,family=family))
    for family,keys in families.items():
        group=[q for q in tests if q['family']==family]
        assert adjust(group)==len(keys)*len(DESIGN)
        signs=[dict(p=q['psign'],primary=1,holm=0.)for q in group]
        assert adjust(signs)==len(group)
        for q,t in zip(group,signs):q['holmsign']=t['holm']
        for key in keys:
            d=[q for q in group if q['key']==key and q['holm']<.05]
            v=[q for q in group if q['key']==key and q['holmsign']<.05]
            row=dict(family=family,key=key,positive=sum(q['mean']>0. for q in d),
                     negative=sum(q['mean']<0. for q in d),null=len(DESIGN)-len(d),
                     signpositive=sum(q['positive']>q['negative']for q in v),
                     signnegative=sum(q['positive']<q['negative']for q in v),signnull=len(DESIGN)-len(v))
            print(*row.values())
            totals.append(row)
    save('ends_geo_slots_bridge_estimates',estimates)
    save('ends_geo_slots_bridge_tests',tests)
    save('ends_geo_slots_bridge_totals',totals)

if __name__=='__main__':
    if sys.argv[1]!='report':neural.configure()
    {'run':run,'replay':run_again,'check':check,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
