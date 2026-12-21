"""Fixed-design natural-coordinate transition ERM with matched physical budgets."""
from common import np,save,table,ROOT,sys,time
from gramaudit_phase_erm import (setup,mesh,pack,part,targets,fit,evaluate,curvature_certificate,
                                lower_control,control_per_point,physical_data,RADIUS)
from gramaudit_sigma_results import describe,holm

SCENARIOS=('none','finite','normal','strong')
CASES=tuple((K,s)for K in (8,16,32,64,128)for s in SCENARIOS)
TRAIN=512
SMALL=128
TEST=1024
REPS=48
BATCH=128
PILOT=3187894000
MAIN=3187900000
METHODS=('raw','pair','all','hard','finite','micro','microphase','zero')


def keys(i,j,pilot=False):
    seed=PILOT+i*100 if pilot else MAIN+3000*i+50*j
    assert seed+20<=(MAIN if pilot else 3187960000)
    return seed


def collect(meta,n,key,reverse=False):
    assert n%BATCH==0
    rows=[physical_data(meta,BATCH,key+j,reverse=reverse and j<n//(BATCH*2),
                        verify=not reverse)for j in range(n//BATCH)]
    z={}
    for k,u in rows[0].items():
        if k=='paired':z[k]=np.vstack([r[k]for r in rows if k in r])
        elif isinstance(u,tuple):z[k]=tuple(np.concatenate([r[k][j]for r in rows])for j in range(2))
        else:z[k]=np.concatenate([r[k]for r in rows])
    return z


def logs(meta,d):
    err=np.linalg.norm(d['x']-d['V'],axis=1)
    ratio=np.linalg.norm(d['x']-d['affine'],axis=1)
    return dict(white_error=np.mean(err**2),micro_error=np.mean(ratio**2),
                thermal_mean=np.mean(np.sum(d['conditional']**2,axis=1)),
                phase=np.mean(np.sum(d['r']**2,axis=1)))


def execute(meta,angular,i,j,pilot=False):
    K,scenario=CASES[i]
    key=keys(i,j,pilot)
    tic=time.perf_counter
    start=tic()
    train=collect(meta,TRAIN,key,True)
    test=collect(meta,TEST,key+10,False)
    physical=tic()
    rows=[]
    T=pack(meta,train['y'],angular)
    E=pack(meta,test['y'],angular)
    testCV=targets(meta,test,'finite')
    extra=logs(meta,test)
    ngrid=len(angular[2])
    avg=np.mean(np.diff(E[2]))
    mx=np.max(np.diff(E[2]))
    grid=tic()
    for n in (SMALL,TRAIN):
        R=part(T,0,n)
        paired=np.vstack([train['y'][:n//2],train['paired'][:n//2]])
        P=pack(meta,paired,angular)
        lower=curvature_certificate(meta,R)
        lower_pair=curvature_certificate(meta,P)
        entries={}
        for method in METHODS:
            timer=tic()
            M=targets(meta,train,method)
            M=(M[0][:n],M[1][:n],M[2],M[3])
            if method=='zero':
                theta=np.zeros(meta['dim'])
                info=dict(kkt=0.,norm=0.,steps=0,loss=0.,min_eig=0.,gap=0.,fallback=0,grad=0.,edge=0)
                cert=0.
            else:
                records=P if method=='pair'else R
                theta,info=fit(meta,records,M)
                cert=(lower_pair if method=='pair'else lower)-lower_control(M)
            fitted=tic()-timer
            raw=evaluate(theta,meta['p'],E)
            cv=raw+control_per_point(theta,testCV)
            if method=='zero':
                assert abs(raw).max()<1.e-9
                raw.fill(0.)
                cv.fill(0.)
            theta14=np.zeros(14)
            theta14[:len(theta)]=theta
            contents=dict(i=i,j=j,seed=key,K=K,scenario=scenario,n=n,test=TEST,method=method,
                          size=meta['dim'],nu=meta['d'].nu,heat=meta['d'].heat,rho=meta['rho'],
                          rank=1./(1.+meta['rho']**2),mesh=ngrid,keep_mean=avg,keep_max=mx,
                          peak=max(train['peak'].max(),test['peak'].max()),**extra,
                          physical=physical-start,angular=grid-physical,fit=fitted,
                          raw=raw.mean(),cv=cv.mean(),raw_sd=raw.std(ddof=1),cv_sd=cv.std(ddof=1),
                          lower=cert,**info,**{'theta'+str(k):v for k,v in enumerate(theta14)})
            assert all(np.isfinite(v)for k,v in contents.items()if k not in ('scenario','method'))
            entries[method]=theta
            rows.append(contents)
        if scenario=='none':assert np.max(abs(entries['all']-entries['finite']))<1.e-7
        if scenario=='normal':
            assert max(np.linalg.norm(entries[k]-entries['finite'])for k in ('hard','all'))<1.e-7
    return rows


def run(worker):
    pilot=worker=='pilot'
    path='gramaudit_phase_trial_'+worker
    rows=table(path)if not pilot and (ROOT/(path+'.csv')).exists() else []
    seen={(int(r['i']),int(r['j']))for r in rows}
    assert len(rows)==len(seen)*len(METHODS)*2
    start=time.perf_counter()
    for i,(K,scenario)in enumerate(CASES):
        if pilot and i not in (0,1,2,3,16,17,18,19):continue
        jobs=[j for j in range(1 if pilot else REPS)if (i,j)not in seen and (pilot or j%2==int(worker))]
        if not jobs:continue
        meta=setup(K,scenario)
        angular=mesh(meta)
        for t,j in enumerate(jobs):
            tick=time.perf_counter()
            update=execute(meta,angular,i,j,pilot)
            rows+=update
            if pilot or t%4==3 or t==len(jobs)-1:
                save(path,rows)
                print(worker,i,j,round(time.perf_counter()-start,2),round(time.perf_counter()-tick,2),
                      max(r['kkt']for r in update),sum(r['fallback']for r in update),flush=True)


def load():
    data={}
    seen=set()
    for worker in (0,1):
        rows=table('gramaudit_phase_trial_'+str(worker))
        assert len(rows)==len(CASES)*REPS*len(METHODS)
        for r in rows:
            i=int(r['i'])
            n=int(r['n'])
            j=int(r['j'])
            name=r['method']
            assert j%2==worker and 0<=j<REPS and n in (SMALL,TRAIN)
            assert (int(r['K']),r['scenario'])==CASES[i] and name in METHODS
            assert keys(i,j)==int(r['seed']) and int(r['test'])==TEST
            key=i,n,name,j
            assert key not in data
            assert float(r['norm'])<=RADIUS+1.e-8 and float(r['kkt'])<5.e-6
            data[key]=r
            if name=='raw'and n==TRAIN:
                vals={int(r['seed'])+start+k for start,m in ((0,TRAIN),(10,TEST))for k in range(m//BATCH)}
                assert not seen&vals and max(vals)<3187960000
                seen|=vals
    return data


def summary():
    data=load()
    tests=[]
    means=[]
    for i,(K,scenario)in enumerate(CASES):
        for n in (SMALL,TRAIN):
            meta=dict(i=i,K=K,scenario=scenario,n=n,test=TEST,reps=REPS)
            col=lambda name,k:np.array([float(data[i,n,name,j][k])for j in range(REPS)])
            for name in METHODS:
                src=data[i,n,name,0]
                summary=dict(meta,method=name,dim=src['size'],nu=src['nu'],heat=src['heat'],rho=src['rho'])
                for k in ('raw','cv','raw_sd','cv_sd','norm','grad','steps','loss','min_eig','edge',
                          'peak','fallback','gap','kkt','lower','white_error','micro_error','thermal_mean','phase'):
                    x=col(name,k)
                    summary[k]=x.mean()
                    summary[k+'_se']=x.std(ddof=1)/np.sqrt(REPS)
                summary['certified']=np.sum(col(name,'lower')>0.)
                summary['maxkkt']=col(name,'kkt').max()
                summary['maxgap']=col(name,'gap').max()
                summary['minlower']=col(name,'lower').min()
                summary['maxpeak']=col(name,'peak').max()
                means.append(summary)
            for baseline in METHODS:
                if baseline=='finite':continue
                if baseline=='all'and scenario in ('none','normal'):continue
                if baseline=='hard'and scenario=='normal':continue
                direct=col(baseline,'raw')-col('finite','raw')
                cv=col(baseline,'cv')-col('finite','cv')
                group='primary'if baseline=='raw' and n==TRAIN and scenario!='strong'else(
                       'prior'if baseline=='zero'else 'others')
                est=describe(cv)
                obs=describe(direct)
                tests.append(dict(**meta,method='finite',baseline=baseline,family=group,**est,
                                  direct=obs['gain'],direct_se=obs['se'],direct_t=obs['p_t'],
                                  direct_sign=obs['p_sign'],direct_wins=obs['wins'],
                                  direct_losses=obs['losses'],direct_low=obs['lower'],direct_high=obs['upper']))
    for group,count in (('primary',15),('prior',40),('others',195)):
        z=[r for r in tests if r['family']==group]
        assert len(z)==count,(group,len(z))
        for k in ('p_t','p_sign','direct_t','direct_sign'):holm(z,k)
        print(group,len(z),sum(r['p_t_holm']<.05 and r['gain']>0. for r in z),
              sum(r['p_t_holm']<.05 and r['gain']<0. for r in z),flush=True)
    save('gramaudit_phase_means',means)
    save('gramaudit_phase_tests',tests)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:run(sys.argv[1])
