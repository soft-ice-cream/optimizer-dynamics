"""Confirmatory nuisance experiment. Records from the same group are always randomized together."""
from gain import *
from orbit_test import SETTINGS
import paired_stats as ps
from concurrent.futures import ProcessPoolExecutor
REPS=20
POINTS=('zero','a20','a35','a55','mixed','curved')
PRIMARY=('clean','broad','matched','raw_adapt','adapt_hard','adapt_mean')
def build(job):
    i,j=job
    name,eps,lam,n=SETTINGS[i]
    f=ROOT/'gains'/f'{name}_{j:02d}.npz'
    if f.exists():
        with np.load(f,allow_pickle=False) as obj:assert 'a351__adapt' in obj
        return
    start=time.perf_counter()
    trainseed=310000000+i*1000000+j*30000
    testseed=320000000+i*10000000+j*400000
    tr=train(trainseed,eps,lam)
    tr0=train(trainseed,eps,lam,'raw')
    data={};diag=[]
    for y in (0,1):
        s=testseed+100000*y
        m=16384 if y==0 else 32768
        x=hs.measured(m,s,eps,False,bool(y),lam)
        g=np.random.default_rng(s+28000)
        sign=g.choice([-1.,1.],m)
        au=g.uniform(0.,.7,m)
        phase=np.exp(2j*np.pi*g.random((m//n,100,n)));phase[:,0]=1.
        for k,amp in zip(POINTS,(0.,.20,.35,.55,None,None)):
            env=k+str(y)
            if k=='curved':z=distort(x,.35*sign,shape=RAMP+.23*np.sin(2*np.pi*RAMP))
            else:z=distort(x,sign*(au if amp is None else amp))
            st=time.perf_counter()
            V,a,p=output(z,n,tr,.35 if k=='a35' else None,k=='a35')
            elapsed=time.perf_counter()-st
            b=estimate(z,n,tr0[3])
            v,q=integrate(z,b,tr0)
            V['raw_adapt']=v[''];V['raw_adapt_ridge']=v['_ridge']
            if k=='a35':
                hf=representation(z,kind='slim')
                for key in ('clean','matched','broad'):V['raw_'+key]=forward(hf,tr0[1][key],tr0[0])
            counts=ps.choices(np.column_stack(list(V.values())),n,phase)
            assert np.isfinite(np.column_stack(list(V.values()))).all()
            for t,key in enumerate(V):data[env+'__'+key]=counts[:,:,t]
            diag.append(dict(case=name,rep=j,env=env,amp='' if amp is None else amp,
              ref=tr[3],estimate=a.mean(),rmse='' if amp is None else np.mean((a-amp)**2)**.5,
              sign_acc='' if k=='zero' else ((p>.5)==(sign>0)).mean(),prob_mse='' if k=='zero' else ((p-(sign>0))**2).mean(),
              infer=elapsed,paths=m,train_sign=tr[4][0][1],train_sign_raw=tr0[4][0][1]))
    np.savez_compressed(f,diag=json.dumps(diag),**data)
    print(name,j,round(time.perf_counter()-start,2),{k:round(float((data['a351__'+k][:,0]<=5).mean()),3)
         for k in ('clean','broad','matched','raw_adapt','adapt')},flush=True)
def comps(name,env,keys):
    if env[-1]!='1':return
    for k in keys:
        if k!='adapt':yield 'adapt',k,(env=='cal_a351' and k in PRIMARY)
    for k in ('clean','matched','broad'):
        if 'raw_'+k in keys:yield k,'raw_'+k,False
def summary():
    records={};diag=[]
    for name,eps,lam,n in SETTINGS:
        for j in range(REPS):
            f=ROOT/'gains'/f'{name}_{j:02d}.npz'
            with np.load(f,allow_pickle=False) as obj:
                diag.extend(json.loads(str(obj['diag'])))
                for tag in obj.files:
                    if tag=='diag':continue
                    env,key=tag.split('__')
                    a=obj[tag]
                    assert a.shape==((32768 if env[-1]=='1' else 16384)//n,2)
                    for k,mode in enumerate(('cal','blind')):records.setdefault((name,mode+'_'+env,key),[]).append(a[:,k])
    assert all(len(v)==REPS for v in records.values())
    ps.write_data('gain',records)
    assert ps.rate_stats('gain',ps.read_data('gain'),comps)==18
    save('gain_diagnostics',diag)
def run():
    (ROOT/'gains').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(build,[(i,j) for j in range(REPS) for i in range(3)]))
    summary()
if __name__=='__main__':run()
