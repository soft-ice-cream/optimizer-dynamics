"""Independent resampling of supervision inputs for a post-hoc sensitivity check."""
from knots_report import *
import warnings
TNETS={'field':'field','first':'first','real':'real','raw':'field_raw'}
def repfile(k,r):return ROOT/'retrain_batches'/f'{k}_{r:02d}.npz'
def refit_file(r):return ROOT/'retrain_models'/f'{r:02d}.npz'
def get_data(k,r):
    dest=repfile(k,r)
    if dest.exists():return
    a=load(testpath(k,r))
    s=source(k,r);d=DESIGN[k]
    assert int(a['seed'])==s and len(a['Y'])==1536
    X=a['b']['X'][512:]
    z,t=conditions(HOLD,s+15000);z=z[512:];t=t[512:]
    assert np.array_equal(stack(z),X[:,12:16])and np.array_equal(t,X[:,16:18])
    F=encode_many(z,t,d,categories(d)[0][80:241])
    H=labels(F,d)
    y=a['Y'][512:]
    w=physics_prior(X)
    ll=lambda q:guarded(physics_log(q,w)[:,None],y)[:,0]
    ref=ll(a['b']['local'][512:])
    e=np.column_stack([ll(high(F[:,::stride],d,y))-ref for stride in (16,8,4,2)])
    assert H.shape==(1024,4,3) and np.isfinite(H).all() and np.isfinite(e).all()
    dump(dest,dict(seed=s,X=X,H=H,error=e))
def refit(r):
    dest=refit_file(r)
    if dest.exists():return
    data=[]
    for k in TRAIN_KEYS:
        u=load(repfile(k,r))
        assert int(u.pop('seed'))==source(k,r)
        data.append(u)
    a=join(data);s=4290000000+1000*r
    assert len(a['X'])==6144
    ix=np.random.default_rng(s+1).permutation(len(a['X']))
    h={k:v[ix]for k,v in a.items()}
    trained=dict(seed=s)
    for tag,kk in TNETS.items():
        with warnings.catch_warnings(record=True)as w:
            warnings.simplefilter('always',ConvergenceWarning)
            model=fit(teach_inputs(h,kk),teach_targets(h,kk),s,.2)
        if any(not issubclass(m.category,ConvergenceWarning)for m in w):raise RuntimeError(w)
        model['warn']=len(w)
        trained[tag]=model
    dump(dest,trained)
def run(w,n):
    t=time.perf_counter()
    for r in range(w,20,n):
        for k in TRAIN_KEYS:
            get_data(k,r)
            print(r,k,round(time.perf_counter()-t,2),flush=True)
        refit(r)
        print('trained',r,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
