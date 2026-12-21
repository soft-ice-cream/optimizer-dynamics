"""Deterministic splits for cross-system posterior assessment."""
from crossdyn_spec import *
from crossdyn_analytic import working
N=2048
LARGE=8192
TEST=8192
REPS=24
CACHE=ROOT/'crossdyn_cache'
MODELS=ROOT/'crossdyn_models'
OUTPUTS=ROOT/'crossdyn_scores'
def seed(law,u,dev=False):
    if law not in LAW or u<0 or u>=REPS or (dev and u>=4):raise ValueError('Invalid case')
    return (1801000000+1000000*list(LAW).index(law) if dev else
            1810000000+10000000*list(LAW).index(law))+100000*u
def path(folder,law,u,dev=False):
    return folder/(('pilot_c_' if dev else 'main_')+law+f'_{u:02d}.npz')
def cases(dev):
    return [(law,u) for u in range(3 if dev else REPS) for law in LAW]
def sample(n,start,law,supervision=0):
    import crossdyn as phy
    if supervision>n or supervision%256:raise ValueError('Use full batches of 256')
    bag={}
    for i in range(0,n,256):
        size=min(n-i,256)
        d=draws(size,start+i//256)
        z=np.random.default_rng(start+1000+i//256).normal(size=size)
        t,jac=coupling(z,AMP)
        rec=dict(z=z,theta=t,jac=jac)
        if i<supervision:
            y,ell,peak,poly=phy.polynomials_at_fixed_noise(d,t,law)
            rec.update(poly)
            stat=tuple(d[j] for j in (0,1,2,3,5,6))
            rec['conditioning']=working(y,law,teacher=stat)
            proxy=proxies(d,law)
            if set(proxy)&set(ell):raise KeyError('Overlapping label and proxy names')
            rec.update({key:value*jac for key,value in ell.items()},**proxy)
        else:y,_,peak=phy.simulate(d,t,law)
        rec.update(features=working(y,law),peak=peak)
        rec.update(obs=y)
        for key,value in rec.items():bag.setdefault(key,[]).append(value)
    return {k:np.concatenate(v,axis=0) for k,v in bag.items()}
def dataset(law,u,dev=False):
    start=seed(law,u,dev)
    train=sample(LARGE,start,law,N)
    test=sample(TEST,start+20000,law,0)
    if not dev:
        from crossdyn_base import reference
        train['base']=reference(train['obs'],law).astype(np.float32)
    assert 'dynamic_energy' in train and np.any(train['dynamic']<0.)
    if law=='rayleigh':assert np.array_equal(train['dynamic'],train['force'])
    out=dict(law=law,u=u,seed=start,train=train,test=test)
    dump(path(CACHE,law,u,dev),out)
    return out
def select(d,n):
    rec={k:v[:n] for k,v in d.items() if len(v)>=n}
    rec['amp']=AMP
    return rec
def run(dev):
    for law,u in cases(dev):
        name=path(CACHE,law,u,dev)
        if name.exists():continue
        start=time.perf_counter()
        d=dataset(law,u,dev)
        print(law,u,round(time.perf_counter()-start,3),d['test']['peak'].max(),flush=True)
if __name__=='__main__':run('--dev' in sys.argv)
