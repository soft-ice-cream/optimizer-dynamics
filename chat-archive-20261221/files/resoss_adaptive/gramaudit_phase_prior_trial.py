"""New held-out trials for the clock-response and thermal-skewness priors.

The old second-order trial was used for method development. All random
seeds in the present trial are new. Clocked design nu/heat=.05 only.
"""
from common import np,save,table,sys,ROOT,time
from gramaudit_phase_order_trial import prepared,one,targets
from gramaudit_phase_prior import corrected
from gramaudit_phase_erm import mesh,pack,fit,control_per_point,evaluate,RADIUS
from gramaudit_phase_angle import angle_control,evaluate_angle,sample_angle
from gramaudit_sigma_results import describe,holm
from scipy.stats import ttest_1samp,binomtest
from gramaudit_phase_interpret import adjust

KSET=(8,16,32,64,128)
MAIN=3187994200
PILOT=3187994000
BATCH=256
TEST=2048
TRAIN=512
SMALL=128
REPS=96
TRAINED=('first','resonant','micro2')
PRIORS=('pd4','ramp','skew','joint','joint_micro')

def seed(i,j,pilot=False):
    k=PILOT+20*i if pilot else MAIN+12*(i*REPS+j)
    assert k+10<=(MAIN if pilot else 3188000000)
    return k

def collect(meta,n,key):
    assert n%BATCH==0
    blocks=[one(meta,BATCH,key+j)[0]for j in range(n//BATCH)]
    return {k:np.concatenate([r[k]for r in blocks])for k in blocks[0]}

def execute(meta,i,j,pilot=False):
    key=seed(i,j,pilot)
    x=collect(meta,TRAIN,key)
    y=collect(meta,TEST,key+2)
    E=pack(meta,y['y'],meta['clock'])
    cv=targets(meta,y,'micro2')
    sv=targets(meta,y,'second')
    K=KSET[i]
    rows=[]
    for n in (SMALL,TRAIN):
        tr={k:v[:n]for k,v in x.items()}
        M=pack(meta,tr['y'],meta['clock'])
        ac=angle_control(meta,tr['G'],tr['w'])
        for method in (TRAINED if n==SMALL else TRAINED+PRIORS):
            if method in TRAINED:
                ctl=targets(meta,tr,method)
                func=None if method=='first'else lambda t:evaluate_angle(t,ac)
                theta,info=fit(meta,M,ctl,extra=func)
                kkt=info['kkt']
                min_eig=info['min_eig']
            else:
                theta=meta['fixed'][method]
                kkt=min_eig=0.
            raw=evaluate(theta,4,E)
            angle=sample_angle(theta,meta,y['G'],y['w'])
            test=raw+control_per_point(theta,cv)+angle
            other=raw+control_per_point(theta,sv)+angle
            norm=np.linalg.norm(theta)
            assert norm<=RADIUS+1.e-10 and kkt<5.e-6
            r=dict(i=i,j=j,seed=key,K=K,n=n,test=TEST,method=method,
                   raw=raw.mean(),cv=test.mean(),slow=other.mean(),kkt=kkt,min_eig=min_eig,
                   norm=norm,peak=max(y['peak'].max(),x['peak'].max()),
                   **{'theta'+str(k):q for k,q in enumerate(theta)})
            assert all(np.isfinite(a)for k,a in r.items()if k!='method')
            rows.append(r)
    return rows

def run(worker):
    pilot=worker=='pilot'
    path='gramaudit_phase_prior_'+worker
    rows=table(path)if not pilot and (ROOT/(path+'.csv')).exists()else []
    seen={(int(r['i']),int(r['j']))for r in rows}
    assert len(rows)==len(seen)*(2*len(TRAINED)+len(PRIORS))
    start=time.perf_counter()
    for i,K in enumerate(KSET):
        if pilot and i not in (0,4):continue
        jobs=[j for j in range(1 if pilot else REPS)if (i,j)not in seen and (pilot or j%2==int(worker))]
        if not jobs:continue
        meta=prepared(K,'finite')
        meta['fixed']=corrected(meta)[0]
        for t,j in enumerate(jobs):
            tick=time.perf_counter()
            update=execute(meta,i,j,pilot)
            rows+=update
            if pilot or t%8==7 or t==len(jobs)-1:
                save(path,rows)
                print(worker,i,j,round(time.perf_counter()-start,2),round(time.perf_counter()-tick,2),
                      max(r['kkt']for r in update),flush=True)

def load():
    data={}
    used=set()
    for worker in (0,1):
        rows=table('gramaudit_phase_prior_'+str(worker))
        assert len(rows)==len(KSET)*(REPS//2)*(2*len(TRAINED)+len(PRIORS))
        for r in rows:
            i,j,n=int(r['i']),int(r['j']),int(r['n'])
            key=i,j,n,r['method']
            assert key not in data and int(r['seed'])==seed(i,j)
            assert j%2==worker and 0<=j<REPS and 0<=i<len(KSET) and int(r['K'])==KSET[i]
            assert n in (SMALL,TRAIN)and r['method']in (TRAINED if n==SMALL else TRAINED+PRIORS)
            assert int(r['test'])==TEST and float(r['kkt'])<5.e-6
            data[key]=r
            if r['method']=='joint':
                z=set(range(seed(i,j),seed(i,j)+10))
                assert not z&used
                used|=z
    return data

def summary():
    data=load()
    tests=[]
    means=[]
    for i,K in enumerate(KSET):
        def col(n,method,k):
            return np.array([float(data[i,j,n,method][k])for j in range(REPS)])
        for n in (SMALL,TRAIN):
            for base in (TRAINED if n==SMALL else TRAINED+PRIORS):
                args=dict(i=i,K=K,n=n,test=TEST,reps=REPS)
                row=dict(args,method=base)
                for name in ('cv','raw','slow','kkt','min_eig','norm','peak'):
                    v=col(n,base,name)
                    row[name]=v.mean()
                    row[name+'_se']=v.std(ddof=1)/np.sqrt(REPS)
                    row[name+'_max']=v.max()
                means.append(row)
                if base=='joint':continue
                group='main'if n==TRAIN and base in ('micro2','pd4','resonant')else(
                      'mechanism'if base in ('ramp','skew','joint_micro')else 'additional')
                row=dict(args,method='joint',baseline=base,family=group)
                for k,prefix in (('cv',''),('raw','direct_'),('slow','slow_')):
                    v=col(n,base,k)-col(TRAIN,'joint',k)
                    out=describe(v)
                    assert max(abs(out['p_t']-ttest_1samp(v,0.).pvalue),abs(
                               out['p_sign']-binomtest(int(np.sum(v>0.)),int(np.sum(v!=0.))).pvalue))<1.e-10
                    for tag,z in out.items():row[prefix+tag]=z
                tests.append(row)
    totals=[]
    for family,count in (('main',15),('mechanism',15),('additional',20)):
        rows=[r for r in tests if r['family']==family]
        assert len(rows)==count
        for prefix in ('','direct_','slow_'):
            for tag in ('p_t','p_sign'):
                key=prefix+tag
                holm(rows,key)
                alt=adjust([r[key]for r in rows])
                assert max(abs(q-r[key+'_holm'])for q,r in zip(alt,rows))<1.e-10
        for n,base in sorted(set((r['n'],r['baseline'])for r in rows)):
            x=[r for r in rows if r['n']==n and r['baseline']==base]
            row=dict(family=family,baseline=base,n=n,count=len(x))
            for prefix in ('','direct_','slow_'):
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
            print(family,n,base,len(x),row['pos'],row['neg'],row['direct_pos'],row['direct_neg'],row['median'])
    save('gramaudit_phase_prior_means',means)
    save('gramaudit_phase_prior_tests',tests)
    save('gramaudit_phase_prior_totals',totals)

if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:run(sys.argv[1])
