"""Paired single-thread CPU cost audit for the bounded posterior experiment.

Measures each alternative from fresh seeds, through actual physical simulation
and default observations-to-features conversion. The 8192-record unlabelled
control is run, not extrapolated. No model training, checkpoint I/O, JIT or
inter-method correctness checks are included in measured times.
"""
import os
for key in ('NUMBA_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS',
            'OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from common import np,save,record,time
import gc,hashlib,sys,platform,psutil,numba,scipy
from pathlib import Path
from threadpoolctl import threadpool_info,threadpool_limits
import period_core as core
import period_readout as readout
import period_bounded as bounded
import period_flow_fast_bounded as fast
import period_tangent_bound as tangent
import period_tangent as parent_tangent
import period_shift as shift
import period_global_shift as gshift
import posterior_data as pdata
import posterior_gate as gate

N=2048
K=12
REPS=15
METHODS=('simulate','labels','fast','all','simulate4')
STAGES=('random_ms','physical_ms','prepare_ms','features_ms','total_ms','cpu_ms',
        'proxy_ms','with_proxy_ms')
BASE=1459000000

def hashes():
    return {mod.__name__:hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
            for mod in (core,readout,bounded,fast,tangent,parent_tangent,shift,gshift,pdata,gate)}

def machine():
    model=platform.processor()
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            model=winreg.QueryValueEx(key,'ProcessorNameString')[0]
    info=[{k:p.get(k)for k in ('user_api','internal_api','version','num_threads','threading_layer')}
          for p in threadpool_info()]
    if any(p['num_threads']!=1 for p in info):raise RuntimeError('Check numerical thread count')
    return dict(model=model,system=platform.platform(),python=sys.version,numpy=np.__version__,
          scipy=scipy.__version__,numba=numba.__version__,numba_threads=numba.get_num_threads(),
          native=info,physical_cores=psutil.cpu_count(logical=False),cpus=psutil.cpu_count(),
          ram_bytes=psutil.virtual_memory().total,
          n=N,K=K,repetitions=REPS,methods=METHODS,block=256,feature_block=512,
          theta='0.8 erf(z/sqrt(2)), z standard normal',tau=core.TAU,S=core.S,
          clock=time.get_clock_info('perf_counter').implementation,
          order='Methods cycle through all positions in blocks of five; shuffle modes each round.')

def run(m,method,seed,rep,pos,size=N):
    n=size*(4 if method=='simulate4' else 1)
    train=method not in ('simulate','simulate4')
    # Generate every data point afresh. The first 2048 records are paired
    # even in the 8192-record comparison with no supervision.
    obs=[];pars=[];scores=[];draw=simulate=0.
    clock=time.perf_counter
    gc.collect()
    psutil.cpu_percent(None)
    cpu=time.process_time();start=clock()
    for k in range(n//256):
        a=clock()
        d=core.draws(256,K,m,seed+k)
        z=np.random.default_rng(seed+1000+k).standard_normal(256)
        t,r=gate.coupling(z)
        b=clock()
        if method=='all':
            y,val=tangent.generate(d,m,t,mode='all')
        elif train:
            y,label,_=(fast.labels if method=='fast' else bounded.labels)(d,m,t)
            val=label['force_clock']
        else:
            y=bounded.simulate(d,m,t)[0]
        c=clock()
        draw+=b-a;simulate+=c-b
        if train:scores.append(val*r)
        obs.append(y);pars.append(np.column_stack((z,t,r)))
    Y=np.concatenate(obs);parameters=np.concatenate(pars)
    label=np.concatenate(scores) if train else None
    prepared=clock()
    features=readout.features(Y,m,batch=512)
    done=clock()
    cpu=time.process_time()-cpu
    load=psutil.cpu_percent(None)
    if not all(np.isfinite(x).all() for x in features.values()):raise ArithmeticError('Feature failed')
    if train and not np.isfinite(label).all():raise ArithmeticError('Nonfinite score')
    if (parameters[:,1]==0.).any() or np.max(abs(parameters[:,1]))>.8:
        raise ArithmeticError('Unexpected coupling')
    row=dict(m=m,method=method,n=n,seed=seed,rep=rep,position=pos,
             random_ms=1.e3*draw,physical_ms=1.e3*simulate,prepare_ms=1.e3*(prepared-start),
             features_ms=1.e3*(done-prepared),total_ms=1.e3*(done-start),cpu_ms=1.e3*cpu,
             system_percent=load,theta_min=parameters[:,1].min(),theta_max=parameters[:,1].max())
    return row,Y[:size].copy(),parameters[:size].copy(),label,{k:x[:size].copy() for k,x in features.items()}

def proxy(m,seed,size=N):
    # Same seeds and draws, timed separately to leave the paired main costs
    # free of the optional physical-gate proxies. Random generation excluded.
    data=[core.draws(256,K,m,seed+k) for k in range(size//256)]
    start=time.perf_counter()
    blocks=[pdata.proxies(d,m) for d in data]
    vals={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    dt=time.perf_counter()-start
    if len(vals['energy'])!=size:raise ArithmeticError('Missing gate proxies')
    return 1.e3*dt

def stats(values):
    a=np.sort(np.asarray(values))
    if len(a)!=REPS:raise ArithmeticError('Incomplete cost audit')
    return dict(median=np.median(a),q25=np.quantile(a,.25),q75=np.quantile(a,.75),
                lower=a[3],upper=a[-4],minimum=a[0],maximum=a[-1])

def summarize(rows):
    summary=[];ratios=[]
    for m in (1,2,3):
        subset=[r for r in rows if r['m']==m]
        for method in METHODS:
            a=[r for r in subset if r['method']==method]
            for stage in STAGES:
                s=stats([r[stage] for r in a])
                summary.append(dict(m=m,method=method,n=a[0]['n'],stage=stage,
                                    per_record_ms=s['median']/a[0]['n'],**s))
        for first,second in (('labels','fast'),('all','fast'),('fast','simulate'),
                             ('labels','simulate'),('all','simulate'),('simulate4','fast'),
                             ('simulate4','labels'),('simulate4','all'),('simulate4','simulate')):
            for stage in ('physical_ms','prepare_ms','total_ms','cpu_ms','with_proxy_ms'):
                v=[]
                for rep in range(REPS):
                    a={r['method']:r[stage] for r in subset if r['rep']==rep}
                    v.append(a[first]/a[second])
                ratios.append(dict(m=m,numerator=first,denominator=second,stage=stage,**stats(v)))
    save('period_global_flow_end_cost',summary)
    save('period_global_flow_end_ratio',ratios)
    for m in (1,2,3):
        print('total ms',m,[(r['method'],round(r['median'],1),round(r['lower'],1),round(r['upper'],1))
                     for r in summary if r['m']==m and r['stage']=='total_ms'],flush=True)

def bench():
    numba.set_num_threads(1)
    meta=machine()
    start_hash=hashes()
    meta['sources']=start_hash
    begin=time.perf_counter()
    for k,meth in enumerate(METHODS):run(3,meth,BASE+5000+k*100,0,0,size=256)
    proxy(3,BASE+6000,size=256)
    meta['warmup_s']=time.perf_counter()-begin
    rows=[];checks=[];orders={}
    rng=np.random.default_rng(BASE+8000)
    for rep in range(REPS):
        for mode in rng.permutation([1,2,3]):
            m=int(mode)
            seed=BASE+200000*m+3000*rep
            if rep%5==0:orders[m]=rng.permutation(METHODS)
            order=np.roll(orders[m],rep%5)
            results={}
            for j,key in enumerate(order):
                method=str(key)
                results[method]=run(m,method,seed,rep,j)
            overhead=proxy(m,seed)
            for key,(row,*_) in results.items():
                row['proxy_ms']=overhead if key not in ('simulate','simulate4') else 0.
                row['with_proxy_ms']=row['total_ms']+row['proxy_ms']
                rows.append(row)
            _,Y,T,_,F=results['simulate']
            wave=max(np.max(abs(r[1]-Y))for r in results.values())
            pars=max(np.max(abs(r[2]-T))for r in results.values())
            feature=max(np.max(abs(r[4][k]-F[k]))for r in results.values() for k in F)
            error=np.max(abs(results['fast'][3]-results['labels'][3]))
            if max(wave,pars,feature,error)>1.e-7:raise ArithmeticError('Matched data check failed')
            checks.append(dict(m=m,seed=seed,rep=rep,y=wave,prior=pars,feature=feature,
                               label=error,proxy_ms=overhead))
            del results
        save('period_global_flow_end_raw',rows)
        save('period_global_flow_end_check',checks)
        print('round',rep+1,'of',REPS,'elapsed',round(time.perf_counter()-begin,2),flush=True)
    meta['unchanged']=start_hash==hashes()
    meta['elapsed_s']=time.perf_counter()-begin
    meta['load_percent']=dict(median=np.median([r['system_percent']for r in rows]),
                              low=min(r['system_percent']for r in rows),
                              high=max(r['system_percent']for r in rows))
    meta['max_errors']={k:max(r[k]for r in checks)for k in ('y','prior','feature','label')}
    record('period_global_flow_end_machine',meta)
    if not meta['unchanged']:raise RuntimeError('Sources changed during measurement')
    summarize(rows)
if __name__=='__main__':
    with threadpool_limits(limits=1):bench()
