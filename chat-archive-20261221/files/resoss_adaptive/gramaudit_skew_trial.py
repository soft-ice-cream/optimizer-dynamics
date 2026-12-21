"""Paired physical NLL of positive conditional non-Gaussian densities.

All weights, normalization, and physical coefficients are frozen before
sampling. Evaluation keeps direct scores, antithetic scores and the same
paired scores with zero-mean projected Hermite controls.
"""
from common import np,save,table,ROOT,sys,time
from coframe_system import draws,physical,S
from coframe_harmonic import _phase
from gramaudit_phase_slow import samples
from gramaudit_skew_moments import source
from gramaudit_skew_metric import prepared,gains,forecasts,controls,NAMES
from gramaudit_sigma_results import describe,holm
from gramaudit_phase_interpret import adjust
from scipy.stats import ttest_1samp,binomtest

SCENES=tuple((K,s)for K in (8,16,32,64,128)for s in ('none','finite'))
MAIN=3182810000
PILOT=3182801000
BATCH=256
PAIRS=1024
REPS=64
PRIMARY=('gauss','tanh','poly')

def seed(i,j,pilot=False):
    q=PILOT+100*i if pilot else MAIN+2000*i+16*j
    assert q+8<(MAIN if pilot else 3182850000)
    return q

def setup_case(i):
    m,d,p=source(*SCENES[i])
    a=prepared(m,d)
    return m,d,p,a,forecasts(d,a)

def batch(pack,e,c):
    m,d,q,aux,f=pack
    s=m['d']
    n=len(c)
    clock=c.sum(axis=(1,2))/np.sqrt(s.K*S)
    z=m['a']['z'].repeat(n,axis=0)
    t=m['a']['t'].repeat(n,axis=0)
    y=physical(z,t,e,c,s)
    h=_phase(c,s.nu*np.sqrt(s.h),s.m)[:,:,s.m:]
    G,_=samples(m,q,y['heat'],h)
    ctl=controls(m,d,aux,G,clock)
    direct,extra=gains(m,d,aux,y['end'],True)
    if s.nu==0.:
        assert np.max(abs(extra[:,1:]))<1.e-10
    return direct,direct-ctl,y['peak'].max(),np.max(abs(extra[:,0]))

def execute(pack,i,j,pilot=False):
    key=seed(i,j,pilot)
    K,case=SCENES[i]
    peak=clip=0.
    rows=[]
    for k in range(PAIRS//BATCH):
        e,c=draws(BATCH,pack[0]['d'],key+k)
        p,u,peak1,clip1=batch(pack,e,c)
        q,v,peak2,clip2=batch(pack,-e,-c)
        peak=max(peak,peak1,peak2)
        clip=max(clip,clip1,clip2)
        rows.append(np.stack([p,.5*(p+q),.5*(u+v),u],axis=2))
    A=np.concatenate(rows)
    assert np.isfinite(A).all()
    out=[]
    for l,name in enumerate(NAMES):
        r=dict(i=i,j=j,seed=key,K=K,scenario=case,pairs=PAIRS,baseline=name,target='edge',
               prediction=pack[-1][name],peak=peak,clip=clip,heat=pack[0]['d'].heat,rho=pack[0]['rho'])
        for q,k in enumerate(('direct','paired','cv','single_cv')):
            r[k]=A[:,l,q].mean()
            r[k+'_sd']=A[:,l,q].std(ddof=1)
        out.append(r)
    return out

def run(worker):
    pilot=worker=='pilot'
    path='gramaudit_skew_'+worker
    rows=table(path)if not pilot and (ROOT/(path+'.csv')).exists()else []
    seen={(int(r['i']),int(r['j']))for r in rows}
    assert len(rows)==len(seen)*len(NAMES)
    start=time.perf_counter()
    for i,(K,case) in enumerate(SCENES):
        if pilot and i not in (0,1,8,9):continue
        jobs=[j for j in range(1 if pilot else REPS)if (i,j)not in seen and (pilot or j%2==int(worker))]
        if not jobs:continue
        pack=setup_case(i)
        for t,j in enumerate(jobs):
            tick=time.perf_counter()
            update=execute(pack,i,j,pilot)
            rows+=update
            if pilot or t%8==7 or t==len(jobs)-1:
                save(path,rows)
                print(worker,i,j,round(time.perf_counter()-start,2),round(time.perf_counter()-tick,2),
                      update[3]['cv'],update[4]['cv'],flush=True)

def load():
    data={}
    used=set()
    for worker in (0,1):
        rows=table('gramaudit_skew_'+str(worker))
        assert len(rows)==len(SCENES)*(REPS//2)*len(NAMES)
        for r in rows:
            i,j=int(r['i']),int(r['j'])
            key=i,j,r['baseline']
            assert key not in data and int(r['seed'])==seed(i,j)
            assert j%2==worker and 0<=j<REPS and 0<=i<len(SCENES)
            assert (int(r['K']),r['scenario'])==SCENES[i] and r['baseline'] in NAMES
            assert int(r['pairs'])==PAIRS
            data[key]=r
            if r['baseline']=='tanh':
                z=set(range(seed(i,j),seed(i,j)+PAIRS//BATCH))
                assert not z&used
                used|=z
    return data

def summary():
    data=load()
    tests=[]
    means=[]
    checks=[]
    for i,(K,scenario)in enumerate(SCENES):
        for base in NAMES:
            col=lambda k:np.array([float(data[i,j,base][k])for j in range(REPS)])
            meta=dict(i=i,K=K,scenario=scenario,pairs=PAIRS,reps=REPS,target='edge',baseline=base,
                      prediction=col('prediction')[0],heat=col('heat')[0],rho=col('rho')[0])
            m=dict(meta,peak=col('peak').max(),clip=col('clip').max())
            z=dict(meta,family='main'if base in PRIMARY else 'secondary')
            for k in ('cv','paired','direct','single_cv'):
                a=col(k)
                u=describe(a)
                m[k]=a.mean()
                m[k+'_se']=u['se']
                m[k+'_sd']=np.sqrt(np.mean(col(k+'_sd')**2))
                assert abs(u['p_t']-ttest_1samp(a,0.).pvalue)<1.e-10
                assert abs(u['p_sign']-binomtest(int(np.sum(a>0.)),int(np.sum(a!=0.))).pvalue)<1.e-10
                for q,v in u.items():z[k+'_'+q]=v
            m['ratio']=m['cv']/m['prediction']
            m['reduction']=m['paired_sd']**2/m['cv_sd']**2
            means.append(m)
            if scenario=='none' and base in ('joint','pd4'):continue
            tests.append(z)
            q=describe(col('cv')-col('paired'))
            checks.append(dict(meta,**q))
    totals=[]
    for family,count in (('main',30),('secondary',40)):
        rows=[r for r in tests if r['family']==family]
        assert len(rows)==count
        for prefix in ('cv_','paired_','direct_','single_cv_'):
            for tag in ('p_t','p_sign'):
                key=prefix+tag
                holm(rows,key)
                alt=adjust([r[key]for r in rows])
                assert max(abs(q-r[key+'_holm'])for q,r in zip(alt,rows))<1.e-10
        for base in sorted(set(r['baseline']for r in rows)):
            x=[r for r in rows if r['baseline']==base]
            row=dict(family=family,baseline=base,count=len(x))
            for prefix in ('cv_','paired_','direct_','single_cv_'):
                good=bad=0
                for r in x:
                    both=max(r[prefix+'p_t_holm'],r[prefix+'p_sign_holm'])<.05
                    if both:
                        good+=int(r[prefix+'gain']>0. and r[prefix+'wins']>r[prefix+'losses'])
                        bad+=int(r[prefix+'gain']<0. and r[prefix+'wins']<r[prefix+'losses'])
                row[prefix+'pos']=good
                row[prefix+'neg']=bad
                for tag,q in zip(('min','median','max'),np.quantile([r[prefix+'gain']for r in x],[0,.5,1.])):
                    row[prefix+tag]=q
            totals.append(row)
            print(family,base,len(x),row['cv_pos'],row['cv_neg'],row['paired_pos'],
                  row['paired_neg'],row['direct_pos'],row['direct_neg'],row['cv_median'])
    holm(checks,'p_t')
    print('min consistency',min(x['p_t_holm']for x in checks))
    save('gramaudit_skew_means',means)
    save('gramaudit_skew_tests',tests)
    save('gramaudit_skew_totals',totals)
    save('gramaudit_skew_consistency',checks)

if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:run(sys.argv[1])
