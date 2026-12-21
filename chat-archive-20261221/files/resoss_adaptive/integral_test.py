"""Independent comparison of analytical angular integration, neural compression and direct fitting."""
from learn_integral import *
import gain
from orbit_test import SETTINGS
from concurrent.futures import ProcessPoolExecutor
import paired_stats as ps
REPS=20
def train_all(i,j):
    name,eps,lam,n=SETTINGS[i]
    seed=610000000+1000000*i+30000*j
    clocks={}
    t=time.perf_counter()
    norm=normalizer(seed+50,eps,'slim')
    clocks['normalization']=time.perf_counter()-t
    methods={}
    for law,L in [('raw',1),('orbit5',5)]:
        t=time.perf_counter()
        path=paths(3840//L,seed+400,eps,lam,law)
        x=path.reshape(-1,12,2)
        clocks['paths_'+law]=time.perf_counter()-t
        t=time.perf_counter()
        z=features(coordinates(x,eps,lam))
        clocks['features_'+law]=time.perf_counter()-t
        t=time.perf_counter()
        y=score(x,eps,lam)
        clocks['labels_'+law]=time.perf_counter()-t
        for tag,steps,target in [('direct_',60,np.ones_like(y)),('kd_',600,y)]:
            t=time.perf_counter()
            methods[tag+law]=train(z,target,seed+9000,steps=steps,L=L)
            clocks[tag+law]=time.perf_counter()-t
        t=time.perf_counter()
        methods['old_'+law]=fit(encode(path,kind='slim'),norm,law,.3,seed+9000,steps=60,rows=480)
        clocks['old_'+law]=time.perf_counter()-t
        if L==1:
            t=time.perf_counter()
            sign=gain.fit_sign(x,seed+332)
            amp=np.cos(gain.FREQ*gain.contrast(x)).mean()
            clocks['gain']=time.perf_counter()-t
    return dict(norm=norm,sign=sign,amp=amp,models=methods),clocks
def export(path,tr):
    obj=dict(norm=np.stack(tr['norm']),sign=tr['sign'],amp=tr['amp'])
    for key,model in tr['models'].items():
        if key.startswith('old_'):w=model
        else:
            obj[key+'_mx']=model['mx'];obj[key+'_sx']=model['sx'];w=model['w']
        for a,t in enumerate(w):obj[key+'_w'+str(a)]=t
    np.savez_compressed(path,**obj)
def restore(path):
    with np.load(path,allow_pickle=False) as f:
        models={}
        for key in [k[:-3] for k in f.files if k.endswith('_w0')]:
            w=[f[key+'_w'+str(i)] for i in range(6)]
            models[key]=w if key.startswith('old_') else dict(w=w,mx=f[key+'_mx'],sx=f[key+'_sx'])
        return dict(norm=f['norm'],sign=f['sign'],amp=float(f['amp']),models=models)
def evaluate(x,i,tr,minimal=False):
    _,eps,lam,n=SETTINGS[i]
    comp=components(x,eps)
    split=reduce_cells(comp,'split')
    c=coordinates(x,eps,lam)
    z=features(c)
    m=tr['models']
    out=dict(analytic=project_cells(split,eps,lam),kd_raw=forward_net(z,m['kd_raw']),fast=integrate(c),
             old_orbit5=forward(representation(x,kind='slim'),m['old_orbit5'],tr['norm']))
    if minimal:return out
    out.update(basic=basic(z),local=weak(split,eps,lam),
        radial=project_cells(reduce_cells(comp,'split',phase=0.),eps,lam),
        blend=project_cells(reduce_cells(comp,'mean'),eps,lam),
        smaller=project_cells(reduce_cells(components(x,eps,1),'mean'),eps,lam,1,12),
        old_raw=forward(representation(x,kind='slim'),m['old_raw'],tr['norm']))
    for key in ('kd_orbit5','direct_raw','direct_orbit5'):out[key]=forward_net(z,m[key])
    return out
def batched(x,i,tr,minimal=False):
    parts=[evaluate(a,i,tr,minimal) for a in np.array_split(x,max(1,len(x)//4096))]
    return {key:np.concatenate([p[key] for p in parts]) for key in parts[0]}
def opposed(x,s,i,tr):
    n=SETTINGS[i][-1]
    r=np.random.default_rng(s+26000).choice([-1.,1.],len(x))
    z=gain.distort(x,.35*r)
    a=gain.estimate(z,n,tr['amp'])
    p=gain.estimate_sign(z,a,tr['sign'])
    off=batched(z,i,tr,True)
    u=batched(gain.distort(z,-a),i,tr,True)
    v=batched(gain.distort(z,a),i,tr,True)
    off.update({'adjust_'+k:p*u[k]+(1.-p)*v[k] for k in u})
    return off
def build(job):
    i,j=job
    name,eps,lam,n=SETTINGS[i]
    dst=ROOT/'integral'/f'{name}_{j:02d}.npz'
    if dst.exists():
        with np.load(dst,allow_pickle=False) as obj:assert 'std1__kd_raw' in obj
        return
    t=time.perf_counter()
    tr,clocks=train_all(i,j)
    if not j:
        path=ROOT/'integral'/f'model_{name}.npz'
        export(path,tr)
        y=paths(32,609000000+100*i,eps,lam,'raw')[:,0]
        p=evaluate(y,i,tr)
        v=evaluate(y,i,restore(path))
        assert max(abs(p[k]-v[k]).max() for k in p)<1.e-12
    store={};stats=[]
    for k in range(4):
        stress=k>=2;on=k%2
        size=32768 if k==1 else 16384
        s=620000000+20000000*i+500000*j+100000*k
        x=hs.measured(size,s,eps,stress,bool(on),lam)
        r=np.exp(2j*np.pi*np.random.default_rng(s+23000).random((size//n,100,n)));r[:,0]=1.
        for key in (('stress',) if stress else ('std','opposed')):
            values=opposed(x,s,i,tr) if key=='opposed' else batched(x,i,tr)
            env=key+str(on)
            Z=np.column_stack(list(values.values()))
            assert np.isfinite(Z).all()
            p=ps.choices(Z,n,r)
            for idx,tag in enumerate(values):
                store[env+'__'+tag]=p[:,:,idx]
                if key!='opposed':
                    y=values['analytic']
                    stats.append(dict(case=name,rep=j,env=env,key=tag,relative_mse=np.mean(abs(values[tag]-y)**2)/np.mean(abs(y)**2)))
    np.savez_compressed(dst,**store,stats=json.dumps(stats),clocks=json.dumps(clocks))
    print(name,j,round(time.perf_counter()-t,1),{k:round(float((store['std1__'+k][:,0]<=5).mean()),3)
        for k in ('analytic','kd_raw','kd_orbit5','fast','old_orbit5')},flush=True)
def comparisons(name,env,keys):
    if not env.endswith('1'):return
    if 'opposed' in env:
        for k in ('analytic','kd_raw','fast','old_orbit5'):
            yield 'adjust_'+k,k,False
            if k!='kd_raw':yield 'adjust_kd_raw','adjust_'+k,False
    else:
        for k in keys:
            if k!='kd_raw':yield 'kd_raw',k,env=='cal_std1' and k in ('analytic','old_orbit5','fast','basic','kd_orbit5')
        for k in ('old_orbit5','radial','local','smaller','blend','fast'):
            yield 'analytic',k,env=='cal_std1' and k=='old_orbit5'
        yield 'direct_orbit5','direct_raw',env=='cal_std1'
def summarize():
    rec={};mom=[];tm=[]
    for name,eps,lam,n in SETTINGS:
        for j in range(REPS):
            with np.load(ROOT/'integral'/f'{name}_{j:02d}.npz',allow_pickle=False) as obj:
                mom.extend(json.loads(str(obj['stats'])))
                tm.append(dict(case=name,rep=j,**json.loads(str(obj['clocks']))))
                for key in obj.files:
                    if key in ('stats','clocks'):continue
                    env,k=key.split('__')
                    v=obj[key]
                    size=32768 if env in ('std1','opposed1') else 16384
                    assert v.shape==(size//n,2)
                    for i,m in enumerate(('cal','blind')):rec.setdefault((name,m+'_'+env,k),[]).append(v[:,i])
    assert all(len(v)==REPS for v in rec.values())
    ps.write_data('integral',rec)
    assert ps.rate_stats('integral',ps.read_data('integral'),comparisons)==21
    save('integral_error',mom);save('integral_training',tm)
def benchmark(loops=25):
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        tr=restore(ROOT/'integral'/f'model_{name}.npz')
        m=tr['models']
        methods=dict(analytic=lambda x:score(x,eps,lam),kd_raw=lambda x:forward_net(features(coordinates(x,eps,lam)),m['kd_raw']),
           fast=lambda x:integrate(coordinates(x,eps,lam)),basic=lambda x:basic(features(coordinates(x,eps,lam))),
           smaller=lambda x:project_cells(reduce_cells(components(x,eps,1),'mean'),eps,lam,1,12),
           old_orbit5=lambda x:forward(representation(x,kind='slim'),m['old_orbit5'],tr['norm']))
        rng=np.random.default_rng(671000000+100000*i)
        ref=paths(2048,671000100+100000*i,eps,lam,'raw')[:,0]
        baseline=evaluate(ref,i,tr)
        for j in range(loops+1):
            for key in rng.permutation(list(methods)):
                t=time.perf_counter()
                y=methods[key](ref)
                d=time.perf_counter()-t
                if j:rows.append(dict(case=name,key=key,rep=j,n=len(ref),micro=1.e6*d/len(ref)))
                else:assert abs(y-baseline[key]).max()<1.e-11
    save('integral_timing',rows)
def run():
    (ROOT/'integral').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(build,[(i,j) for j in range(REPS) for i in range(3)]))
    summarize()
    benchmark()
if __name__=='__main__':run()
