"""Locked transition experiment. Separate NumPy/Numba simulation, CUDA, and scoring."""
from quotient_mle import *
from quotient_finite import speed,endpoint
from phaseop_fit import training as fit_joint
from phaseop_fit import simple as fit_ridge
from coframe_fit import evaluate as joint_prediction
DESIGNS={k:design(m,i)for k,m,i in [('A',3,2),('B',3,3),('C',3,11),('D',3,7),('E',2,2),('F',3,0)]}
DESIGNS.update(G=Spec(m=3,K=4,tau=.48,nu=.02,heat=.25),H=Spec(m=3,K=4,tau=.48,nu=0.,heat=.25))
R=20
BUDGET=(2048,8192)
HOLD=4096
CASES=[(k,r)for r in range(R)for k in DESIGNS]
KEYS=['plain','along_microphase','project_microphase','clock_microphase','clock_full','clock_micro','clock_thermal']
MAIN='clock_microphase'
TESTS=['anchor','plain','along_microphase','clock_full','clock_micro','joint','ridge']
def seed(k,r):
    return 3800000000+list(DESIGNS).index(k)*1000000+40000*r
def dataset(k,r):return ROOT/'phaseform_cache'/f'data_{k}_{r:02d}.npz'
def params(k,r):return ROOT/'phaseform_models'/f'model_{k}_{r:02d}.npz'
def results(k,r):return ROOT/'phaseform_scores'/f'marginal_{k}_{r:02d}.npz'
def assemble(z,t,d,s,keep=96):
    n=len(z);g,a=input_data(z,t,d)
    e,c=draws(n,d,s)
    q=physical(z,t,e,c,d)
    x,y,v,r=values(a,g,d,q,c)
    x=x-a['offset']
    L,N=micro.corrected(x,r,z,t,e,c,q,d,a)
    row=dict(raw=moments(x),full=correction(x,y),thermal=thermal_adjust(x,v,r,a),micro=L,microphase=N,
             feature=a['feature'],peak=q['peak'])
    Y=stack(q['end'])
    size=95 if 0.<d.nu<.05 else max(640,128*int(np.ceil(d.m*d.nu/d.heat)))
    prob=[]
    for j in range(0,n,128):
        idx=slice(j,j+128)
        prob.append(points({k:v[idx]for k,v in a.items()},Y[idx],d,size,7.5,keep))
    p={k:np.concatenate([v[k]for v in prob])for k in prob[0]}
    p.update(speed=speed(a,d,True),standard=endpoint(q['phi'][:,-1],d),end=Y)
    return row,light(p)
def join(rows):
    out={k:np.concatenate([r[k]for r in rows])for k in rows[0]}
    if not all(np.isfinite(x).all()for x in out.values()):raise ArithmeticError('data')
    return out
def generation(d,s,n=8192):
    z,t=conditions(n,s)
    u=[]
    for j in range(0,n,1024):
        i=slice(j,j+1024)
        u.append(assemble(z[i],t[i],d,s+1+100*(j//1024)))
    return join([x[0]for x in u]),join([x[1]for x in u])
def holdout(d,s,n=HOLD):
    z,t=conditions(n,s+15000)
    out=[]
    for j in range(0,n,1024):
        i=slice(j,j+1024)
        v,w=z[i],t[i]
        g,a=input_data(v,w,d)
        obs=[];sat=[]
        for l in range(2):
            e,c=draws(len(v),d,s+15001+100*(j//1024)+l)
            q=physical(v,w,e,c,d,False)
            obs.append(stack(q['end']));sat.append(q['peak'])
        out.append(dict(z=v,t=w,end=np.stack(obs,1),peak=np.stack(sat,1),feature=a['feature']))
    return join(out)
def generate(k,r):
    if dataset(k,r).exists():return
    d=DESIGNS[k];s=seed(k,r)
    tic=time.perf_counter()
    a,p=generation(d,s)
    t=time.perf_counter()-tic
    rows=[]
    for n in BUDGET:
        h=p['discard'][:n]
        rows.append(dict(group=k,r=r,s=s,n=n,seconds=t,sat=(a['peak'][:n]>4.).mean(),
             peak=a['peak'][:n].max(),mass=h.mean(),max_mass=h.max(),p999=np.quantile(h,.999)))
    save(f'phaseform_gen_{k}_{r:02d}',rows)
    dump(dataset(k,r),dict(a=a,p=p,s=s))
def choose_cfg(n):return MLE(n=n,steps=300,adaptive=True)
def train_one(k,r,device='cuda'):
    if params(k,r).exists():return
    v=load(dataset(k,r));a=v['a'];p=v['p']
    d=DESIGNS[k];s=seed(k,r)
    assert int(v['s'])==s
    trained={'seed':s};log=[]
    for n in BUDGET:
        cfg=choose_cfg(n)
        tic=time.perf_counter()
        w=train(a,p,d,cfg,KEYS,s+30000,device)
        sec=time.perf_counter()-tic
        tic=time.perf_counter()
        b={'feature':a['feature'][:256]}
        x,t=fit_joint(a,b,Config(n=n,width=64,steps=480,l2=.2),['microphase'],s+30000,device)
        jt=time.perf_counter()-tic
        w.update(joint=x['microphase'])
        for key,meta in w.items():
            trained[f'{n}_{key}']=meta
            log.append(dict(group=k,r=r,n=n,key=key,s=s,seconds_batch=jt if key=='joint'else sec,
                      batch_models=1 if key=='joint'else len(KEYS),export=meta['export'],distinct=meta['distinct']))
    save(f'phaseform_train_{k}_{r:02d}',log)
    dump(params(k,r),trained)
def rawpred(b,w):
    return joint_prediction(b['feature'],w)if str(w['method'])=='microphase' else decision(b,w)
def make_predictions(a,b,trained):
    pred={'anchor':np.zeros((len(b['z']),14))}
    for n in BUDGET:
        for name in KEYS:
            k=f'{n}_{name}'
            pred['MLE_'+k]=decision(b,trained[k])
        pred[f'{n}_joint']=joint_prediction(b['feature'],trained[f'{n}_joint'])
        pred[f'{n}_ridge']=fit_ridge(a,b,n,['microphase'],.03)['microphase']
    return pred
def label(k):return k[4:]if k.startswith('MLE_')else k
def test(k,r):
    if results(k,r).exists():return
    v=load(dataset(k,r))
    a=v['a'];d=DESIGNS[k]
    s=seed(k,r);trained=load(params(k,r))
    if int(v['s'])!=s or int(trained['seed'])!=s:raise ValueError('seeds')
    tic=time.perf_counter()
    b=holdout(d,s)
    pred=make_predictions(a,b,trained)
    n=mesh(d)
    keys,raw,clip=score(b,d,pred,n,9.,False)
    safe=guarded(raw,b['end'])
    idx=np.unique(np.r_[np.arange(16),raw[:,:,0].min(1).argmin()])
    _,check,_=score({k:v[idx]for k,v in b.items()},d,{k:v[idx]for k,v in pred.items()},2*n,11.,False)
    error=abs(safe[idx]-guarded(check,b['end'][idx]))
    rawerr=abs(raw[idx]-check)
    if not np.isfinite(safe).all():raise ValueError('scores')
    rows=[]
    for j,name in enumerate(keys):
        h=label(name)
        rows.append(dict(group=k,r=r,key=h,seed=s,n=HOLD,rep=2,mesh=n,
           gain=(safe[:,:,j]-safe[:,:,0]).mean(),raw_gain=(raw[:,:,j]-raw[:,:,0]).mean(),
           ll=safe[:,:,j].mean(),raw=raw[:,:,j].mean(),clip=clip[:,j].mean(),
           numerical=error[:,:,j].max(),numeric_raw=rawerr[:,:,j].max(),
           worst=safe[:,:,j].min(),hardest=raw[:,:,j].min(),sat=(b['peak']>4.).mean()))
    save(f'phaseform_test_{k}_{r:02d}',rows)
    # Store scores by endpoint (aggregates above are double). Double precision
    # differences are stored in 64 consecutive blocks for independent checking.
    dump(results(k,r),dict(seed=s,keys=np.array([label(z)for z in keys]),seconds=time.perf_counter()-tic,
         safe=safe.reshape(64,-1,len(keys)).mean(1),raw=raw.reshape(64,-1,len(keys)).mean(1),
         gap=(safe-safe[:,:,:1]).astype(np.float32),peak=b['peak'],clip=clip))
def check():
    out=[]
    for j,k in enumerate(DESIGNS):
        d=DESIGNS[k];s=3790000000+100000*j
        a,p=generation(d,s,256)
        z,t=conditions(256,s)
        g,r=input_data(z,t,d)
        e,c=draws(256,d,s+1)
        alt=training_sample(z,t,d,r,g,e,c,True)
        truth=max(abs(a[name]-alt[name]).max()for name in ('raw','microphase','micro','full','thermal'))
        b=holdout(d,s,32)
        u=data(32,d,s+15000,2,False)
        diff=max(abs(b[x]-u[x]).max()for x in ('end','feature','peak'))
        high=points(r,p['end'],d,max(2*mesh(d),1024),10.,128)
        delta=abs(high['score']-p['score']).max()
        row=dict(group=k,paired=truth,feature=diff,mass=p['discard'].max(),score=delta)
        print(row,flush=True);out.append(row)
        assert max(truth,diff)<1.e-9
    save('phaseform_check',out)
def run(mode,worker=0,total=1,lower=0,upper=999):
    if mode=='train':
        import torch
        torch.set_num_threads(1)
        print(torch.cuda.get_device_name(),flush=True)
    fn={'train':train_one,'data':generate,'test':test}[mode]
    tic=time.perf_counter()
    for j,(k,r)in enumerate(CASES):
        if j%total!=worker or j<lower or j>=upper:continue
        fn(k,r)
        print(mode,j,k,r,round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:run(sys.argv[1],*map(int,sys.argv[2:]))
