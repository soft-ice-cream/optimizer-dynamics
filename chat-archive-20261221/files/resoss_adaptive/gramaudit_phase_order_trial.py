"""Full ERM trial for the quadratic thermal and clock-curvature controls.

CPU only. Use workers 0 and 1 on distinct seeds. No test scores enter fit().
"""
from common import np,save,table,ROOT,sys,time
from gramaudit_phase_erm import (setup,mesh,pack,part,fit,evaluate,encode,decode,
    control_per_point,curvature_certificate,lower_control,objective,compress,RADIUS)
from coframe_system import physical,draws,stack,phasor,S
from phaseop import columns,fast_curve,heat_sample
from coframe_harmonic import _phase
from gramaudit_phase_micro import variations,zero_variation,micro_moments
from gramaudit_phase_slow import plan,samples,second_moments,natural,endpoint_features
from gramaudit_phase_angle import angle_control,evaluate_angle,sample_angle
from gramaudit_phase_order_check import exact_angular_score
from gramaudit_phase_analytic import no_clock
from gramaudit_phase_response import cached,apply
from gramaudit_sigma_results import describe,holm

CASES=tuple((K,z)for K in (8,16,32,64,128)for z in ('none','finite'))
TRAIN=512
SMALL=128
TEST=1024
REPS=64
BATCH=128
PILOT=3187963000
MAIN=3187964000
FITTED=('raw','first','micro1','thermal','endpoint','second','micro2','resonant')
ANALYTIC=('zero','prior2','priorcov','pd2','pd4')
METHODS=FITTED+ANALYTIC
ANGULAR=('endpoint','second','micro2','resonant')

def key_for(i,j,pilot=False):
    x=PILOT+100*i if pilot else MAIN+3000*i+40*j
    assert x+20<(MAIN if pilot else 3187994000)
    return x

def prepared(K,scenario):
    meta=setup(K,scenario)
    assert meta['p']==4
    angle=mesh(meta)
    t0=time.perf_counter()
    slow=plan(meta)
    t1=time.perf_counter()
    micro=no_clock(meta)
    t2=time.perf_counter()
    response=cached(meta)
    t3=time.perf_counter()
    prior=dict(zero=np.zeros(14),
               prior2=natural(slow['average'],np.eye(4)),
               priorcov=natural(slow['average'],np.eye(4)+slow['cov']),
               pd2=natural(micro['two'],micro['cov2']),pd4=natural(micro['mean'],micro['cov']))
    assert max(np.linalg.norm(x)for x in prior.values())<RADIUS
    meta.update(slow=slow,micro=micro,prior=prior,clock=angle,response=response,
                plan_slow=t1-t0,plan_micro=t2-t1,plan_response=t3-t2)
    return meta

def one(meta,n,key):
    d=meta['d']
    z=meta['a']['z'].repeat(n,axis=0)
    t=meta['a']['t'].repeat(n,axis=0)
    tic=time.perf_counter
    t0=tic()
    e,c=draws(n,d,key)
    q=physical(z,t,e,c,d)
    t1=tic()
    phi=q['phi'][:,-1]
    w=c.sum(axis=(1,2))/np.sqrt(d.K*S)
    H=_phase(c,d.nu*np.sqrt(d.h),d.m)[:,:,d.m:]
    offset=meta['center']+fast_curve(d,phi)@meta['D'].T
    X=(stack(q['end']*phasor(-phi[:,None]*d.freq))-offset)@meta['W'].T
    t2=tic()
    r=meta['center']+columns(H)@meta['D'].T-offset
    V=(heat_sample(meta['g'],q)+r)@meta['W'].T
    t3=tic()
    G,Q=samples(meta,meta['slow'],q['heat'],H)
    t4=tic()
    y,u,v,m,P=variations(meta,e,c)
    W=meta['W']
    Z=(y-offset)@W.T
    U=u@W.T
    T=v@W.T
    B=m@W.T
    C=W@P@W.T
    t5=tic()
    Y=apply(meta,meta['response'],e,c)
    t6=tic()
    return (dict(y=q['end'],peak=q['peak'],w=w,X=X,G=G,Q=Q,Z=Z,U=U,T=T,B=B,C=C,V=V,
                 matched=Y+r@W.T,matched_thermal=Y),
            np.diff([t0,t1,t2,t3,t4,t5,t6]))

def collect(meta,n,key):
    assert n%BATCH==0
    z=[one(meta,BATCH,key+j)for j in range(n//BATCH)]
    return ({k:np.concatenate([x[k]for x,t in z])for k in z[0][0]},
            np.sum([t for x,t in z],axis=0))

def targets(meta,data,key):
    b=meta['b']
    z=data
    w=z['w']
    G,Q=z['G'],z['Q']
    if key=='raw':return np.zeros_like(G),np.zeros((len(G),4,4)),np.zeros(4),1.
    if key=='first':
        return second_moments(z['V'],np.zeros_like(G),np.zeros(4),b,w)
    if key=='micro1':
        U= z['U']
        D=z['Z']
        T=U[:,:,None]*(.5*U+D)[:,None,:]
        a=w[:,None]*b
        E=T+U[:,:,None]*a[:,None,:]
        return U+a,E+E.swapaxes(1,2)-z['C']+(w*w-1.)[:,None,None]*np.outer(b,b),b,1.
    if key=='micro2':
        return micro_moments(z['U'],z['T'],z['B'],z['C'],b,w,meta['micro']['two'])
    if key=='resonant':
        x,E,_,_=second_moments(z['matched'],Q,meta['slow']['average'],b,w)
        return x,E+np.eye(4)-meta['response']['full'],b,1.
    if key=='endpoint':Q=endpoint_features(G,meta['slow'])
    if key not in ('second','thermal','endpoint'):raise KeyError(key)
    return second_moments(G,Q,meta['slow']['average'],b,w)

def sample_scores(records):
    F,logp,idx=records
    v=np.exp(logp)
    a=np.add.reduceat(F*v[:,None],idx[:-1],axis=0)
    return -a/np.add.reduceat(v,idx[:-1])[:,None]

def initial_control(M):
    x,Y,b,_=M
    Q=np.linalg.inv(np.eye(4)+np.outer(b,b))
    return encode(x@Q,Q@Y@Q)

def pack_error(meta,data):
    z=data
    err=lambda v:np.square(v).sum(axis=1).mean()
    Q=z['Q']
    endpoint=endpoint_features(z['G'],meta['slow'])
    B=np.linalg.inv(np.eye(4)+np.outer(meta['b'],meta['b']))
    return dict(affine=err(z['X']-z['V']),true_affine=err(z['X']-z['U']-z['Z']),
                quadratic=err(z['X']-z['G']-Q),true_quad=err(z['X']-z['U']-z['Z']-z['T']),
                matched=err(z['X']-z['matched']-Q),lin_match=err(z['U']-z['matched_thermal']),
                old_g=err(z['G']-z['V']),clock_zero=err(z['Z']),thermal=err(Q),
                lower_emp=err((Q-endpoint)@B),first_error=err(z['U']-z['G']),
                second_error=err(z['T']-Q),mean_error=err(z['B']-meta['slow']['average']))

def execute(meta,i,j,pilot=False):
    tic=time.perf_counter
    start=tic()
    key=key_for(i,j,pilot)
    K,scenario=CASES[i]
    train,cost=collect(meta,TRAIN,key)
    valid,_=collect(meta,TEST,key+10)
    extra=pack_error(meta,valid)
    T=pack(meta,train['y'],meta['clock'])
    E=pack(meta,valid['y'],meta['clock'])
    b=meta['b']
    B=np.linalg.inv(np.eye(4)+np.outer(b,b))
    avg=meta['slow']['average']
    tm=targets(meta,valid,'micro2')
    sm=targets(meta,valid,'second')
    angles=exact_angular_score(meta,train['G'],train['w'])if scenario!='none'else np.zeros((TRAIN,14))
    sr=sample_scores(T)
    rows=[]
    for n in (SMALL,TRAIN):
        r=part(T,0,n)
        lower=curvature_certificate(meta,r)
        records={k:v[:n]for k,v in train.items()}
        ac=angle_control(meta,records['G'],records['w'])
        out={}
        for method in METHODS:
            timer=tic()
            if method in FITTED:
                M=targets(meta,records,method)
                angle=method in ANGULAR and ac is not None
                func=(lambda t:evaluate_angle(t,ac))if angle else None
                θ,info=fit(meta,r,M,extra=func)
                z=np.zeros_like(θ)
                g=sr[:n]+initial_control(M)
                grad=objective(z,4,r,compress(M))[1]
                if angle:
                    g-=angles[:n]
                    grad+=func(z)[1]
                discrepancy=np.max(abs(g.mean(0)-grad))
                assert discrepancy<5.e-10,(method,i,j,n,discrepancy)
                cert=lower-lower_control(M)if not angle else -1.e20
                variance=g.var(axis=0,ddof=1).sum()
                mean_var=g[:,:4].var(axis=0,ddof=1).sum()
                prior_bias=np.linalg.norm(g.mean(0)[:4]+B@avg)
            else:
                θ=meta['prior'][method]
                info=dict(kkt=0.,norm=np.linalg.norm(θ),steps=0,loss=0.,min_eig=0.,
                          gap=0.,fallback=0,grad=0.,edge=0)
                variance=mean_var=prior_bias=cert=discrepancy=0.
            fit_seconds=tic()-timer
            raw=evaluate(θ,4,E)
            phi=sample_angle(θ,meta,valid['G'],valid['w'])
            cv=raw+control_per_point(θ,tm)+phi
            sv=raw+control_per_point(θ,sm)+phi
            if method=='zero':
                assert max(abs(x).max()for x in (raw,cv,sv))<1.e-10
                raw.fill(0.)
                cv.fill(0.)
                sv.fill(0.)
            out[method]=θ
            row=dict(i=i,j=j,seed=key,K=K,scenario=scenario,n=n,test=TEST,method=method,
                     nu=meta['d'].nu,heat=meta['d'].heat,rho=meta['rho'],
                     raw=raw.mean(),cv=cv.mean(),slow=sv.mean(),
                     raw_sd=raw.std(ddof=1),cv_sd=cv.std(ddof=1),slow_sd=sv.std(ddof=1),
                     peak=max(valid['peak'].max(),train['peak'].max()),
                     v=variance,v_mean=mean_var,diff=discrepancy,mean_dev=prior_bias,
                     lower=meta['slow']['lower'],analytic_signal=.5*avg@B@avg,cert=cert,
                     true_mean=np.linalg.norm(meta['micro']['two']),slow_mean=np.linalg.norm(avg),
                     plan_slow=meta['plan_slow'],plan_micro=meta['plan_micro'],plan_response=meta['plan_response'],
                     physical=cost[0],shared=cost[1],old=cost[2],quadratic_slow=cost[3],
                     quadratic_micro=cost[4],applied=cost[5],fit=fit_seconds,**extra,**info,
                     **{'theta'+str(a):x for a,x in enumerate(θ)})
            assert all(np.isfinite(x)for k,x in row.items()if k not in ('method','scenario'))
            rows.append(row)
        if scenario=='none':assert np.max(abs(out['thermal']-out['second']))<1.e-12
    return rows

def run(worker):
    pilot=worker=='pilot'
    path='gramaudit_phase_order_'+worker
    rows=table(path)if not pilot and (ROOT/(path+'.csv')).exists()else []
    seen={(int(r['i']),int(r['j']))for r in rows}
    assert len(rows)==len(seen)*len(METHODS)*2
    start=time.perf_counter()
    for i,(K,case) in enumerate(CASES):
        if pilot and i not in (0,1,8,9):continue
        jobs=[j for j in range(1 if pilot else REPS)if (i,j)not in seen and (pilot or j%2==int(worker))]
        if not jobs:continue
        meta=prepared(K,case)
        for t,j in enumerate(jobs):
            tick=time.perf_counter()
            update=execute(meta,i,j,pilot)
            rows+=update
            if pilot or t%8==7 or t==len(jobs)-1:
                save(path,rows)
                print(worker,i,j,round(time.perf_counter()-start,2),round(time.perf_counter()-tick,2),
                      max(r['kkt']for r in update),sum(r['fallback']for r in update),flush=True)

def load():
    data={}
    seen=set()
    for worker in (0,1):
        rows=table('gramaudit_phase_order_'+str(worker))
        assert len(rows)==len(CASES)*REPS*len(METHODS)
        for r in rows:
            i,n,j=int(r['i']),int(r['n']),int(r['j'])
            name=r['method']
            assert j%2==worker and 0<=j<REPS and n in (SMALL,TRAIN)
            assert (int(r['K']),r['scenario'])==CASES[i] and name in METHODS
            assert key_for(i,j)==int(r['seed']) and int(r['test'])==TEST
            key=i,n,name,j
            assert key not in data
            assert float(r['norm'])<=RADIUS+1.e-8 and float(r['kkt'])<5.e-6
            data[key]=r
            if name=='raw'and n==TRAIN:
                vals={int(r['seed'])+start+k for start,m in ((0,TRAIN),(10,TEST))for k in range(m//BATCH)}
                assert not seen&vals and max(vals)<3187994000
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
                row=dict(meta,method=name,nu=src['nu'],heat=src['heat'],rho=src['rho'])
                start=list(src).index('raw')
                end=list(src).index('theta0')
                for k in list(src)[start:end]:
                    a=col(name,k)
                    row[k]=a.mean()
                    row[k+'_se']=a.std(ddof=1)/np.sqrt(REPS)
                row['certified']=np.sum(col(name,'cert')>0.)
                for k in ('kkt','gap','peak','diff','norm'):row['max_'+k]=col(name,k).max()
                row['min_eig_path']=col(name,'min_eig').min()
                means.append(row)
            pairs=[('second',a)for a in METHODS if a not in ('second','resonant')
                   and not(a=='thermal'and scenario=='none')]
            pairs+=[('resonant',a)for a in ('second','micro2','pd4','micro1','first','pd2')]
            for target,base in pairs:
                group='primary'if base in ('first','endpoint','prior2')and n==TRAIN else(
                      'strong'if base in ('pd4','micro2')else 'others')
                if target=='resonant':group='resonant'
                est=describe(col(base,'cv')-col(target,'cv'))
                obs=describe(col(base,'raw')-col(target,'raw'))
                alt=describe(col(base,'slow')-col(target,'slow'))
                tests.append(dict(**meta,method=target,baseline=base,family=group,**est,
                                  direct=obs['gain'],direct_se=obs['se'],direct_t=obs['p_t'],
                                  direct_sign=obs['p_sign'],direct_wins=obs['wins'],
                                  direct_losses=obs['losses'],direct_low=obs['lower'],direct_high=obs['upper'],
                                  slow=alt['gain'],slow_se=alt['se'],slow_t=alt['p_t'],slow_sign=alt['p_sign'],
                                  slow_wins=alt['wins'],slow_losses=alt['losses']))
    for group,count in (('primary',30),('strong',40),('others',140),('resonant',120)):
        z=[r for r in tests if r['family']==group]
        assert len(z)==count,(group,len(z))
        for k in ('p_t','p_sign','direct_t','direct_sign','slow_t','slow_sign'):holm(z,k)
        print(group,len(z),sum(r['p_t_holm']<.05 and r['gain']>0. for r in z),
              sum(r['p_t_holm']<.05 and r['gain']<0. for r in z),flush=True)
    save('gramaudit_phase_order_means',means)
    save('gramaudit_phase_order_tests',tests)

if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:run(sys.argv[1])
