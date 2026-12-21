from modal_likelihood import *
import layer as layer
import paired_stats as ps
from modal_test import CONFIG,ProcessPoolExecutor
REPS=16
def config(i):
    name,case,eps,lam,n=CONFIG[i]
    ell=1 if name=='pend' else 2
    return name,case,eps,lam,n,2 if case=='pendulum' else 3,ell
def train(i,j):
    name,case,eps,lam,n,m,ell=config(i)
    s=520000000+1000000*i+30000*j
    x=flatten(group(4096,s+50,case,eps,0.))
    base=rep(x,m,ell)
    stats=layer.scale(*base,result(x,m,eps,lam,ell))
    norm=base[1].mean(0),base[1].std(0)+1.e-8
    models={};other={}
    for l,tag in [(1,'raw'),(2*ell+1,'cycle')]:
        z=group(3840//l,s+400,case,eps,lam,l,name=='pend')
        h,f=encode_x(z,m,ell)
        V=result(flatten(z),m,eps,lam,ell).reshape(h.shape)
        law='raw' if l==1 else 'orbit'+str(l)
        other[tag]=fit((h,f),norm,law,.3,s+9000,steps=60,rows=480)
        other[tag+'_ridge']=ridge((h,f),norm,law,reg=.1)
        for skip in (False,True):
            k='residual' if skip else 'feature'
            models[k+'_'+tag]=layer.train(h,f,V,stats,s+9000,skip=skip)
    return norm,other,models
def predict_all(x,i,tr):
    name,case,eps,lam,n,m,ell=config(i)
    norm,basic,models=tr
    h,f=rep(x,m,ell)
    terms=geometry(x,m,eps)
    v=projection(terms,m,eps,lam,ell)
    out=dict(analytic=v,hand=hand(x,m)['hand'+str(ell)],
        fixed=result(x,m,eps,lam,ell,sigma='fixed'),mean=projection(terms,m,eps,lam,ell,points=1),
        omit=projection(terms,m,eps,lam,ell,secular=False))
    if m==2:assert np.allclose(v,out['mean']) and np.allclose(v,out['omit'])
    for key,w in basic.items():out[key]=forward((h,f),w,norm)
    for key,model in models.items():
        out[key],out[key+'_ridge']=layer.predict(h,f,v,model)
    return out
def build(job):
    i,j=job
    name,case,eps,lam,n,m,ell=config(i)
    dst=ROOT/'angular_likelihood'/f'{name}_{j:02d}.npz'
    if dst.exists():
        with np.load(dst,allow_pickle=False) as obj:assert 'on__analytic' in obj
        return
    t=time.perf_counter()
    tr=train(i,j)
    data={}
    for yz,env in enumerate(('off','on')):
        s=530000000+10000000*i+500000*j+100000*yz
        x=measured(16384,s,case,eps,lam*yz,name=='flip')
        out=predict_all(x,i,tr)
        y=np.column_stack(list(out.values()))
        assert np.isfinite(y).all()
        r=np.exp(2j*np.pi*np.random.default_rng(s+23000).random((len(x)//n,100,n)));r[:,0]=1.
        p=ps.choices(y,n,r**ell)
        for k,key in enumerate(out):data[env+'__'+key]=p[:,:,k]
    np.savez_compressed(dst,**data)
    print(name,j,round(time.perf_counter()-t,1),{k:round(float((data['on__'+k][:,0]<=5).mean()),3)
             for k in ('analytic','hand','cycle','feature_cycle','residual_cycle')},flush=True)
def comps(name,env,keys):
    if env.endswith('_on'):
        for k in keys:
            if k!='analytic':yield 'analytic',k,k in ('hand','cycle','cycle_ridge','residual_cycle') and env=='cal_on'
        for k in ('feature','residual'):
            yield k+'_cycle',k+'_raw',env=='cal_on' and k=='feature'
def summary():
    records={}
    for name,case,eps,lam,n in CONFIG:
        for j in range(REPS):
            with np.load(ROOT/'angular_likelihood'/f'{name}_{j:02d}.npz',allow_pickle=False) as obj:
                for tag in obj.files:
                    env,key=tag.split('__')
                    p=obj[tag]
                    assert p.shape==(16384//n,2)
                    for t,k in enumerate(('cal','blind')):records.setdefault((name,k+'_'+env,key),[]).append(p[:,t])
    assert all(len(q)==REPS for q in records.values())
    ps.write_data('likelihood',records)
    assert ps.rate_stats('likelihood',ps.read_data('likelihood'),comps)==25
def run():
    (ROOT/'angular_likelihood').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(build,[(i,j) for j in range(REPS) for i in range(5)]))
    summary()
if __name__=='__main__':run()
