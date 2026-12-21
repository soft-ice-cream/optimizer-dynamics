"""Independent networks trained on a response error or one terminal draw."""
from curve_teacher import *
from skew_dev import feature
from sklearn.exceptions import ConvergenceWarning
import warnings

TAGS=['field','real','first','square','field_raw','field_drop','field_polar','field_wrong',
      'real_raw','real_drop','real_polar']
BUDGETS=(512,12288)
N_INIT=5
PERMUTATION=4130000000
S0=4131000000

def teach_path(tag,n,j):
    return ROOT/'curve_teacher_models'/f'{tag}_{n}_{j}.npz'

def teach_inputs(a,name):
    mode=name.partition('_')[2]
    x=a['X']
    if not mode:return inputs(a,'slow')
    if mode=='raw':return inputs(a,'raw')
    if mode=='drop':
        h=x.copy();h[:,[5,6,7,8,10,11]]=0.
        return inputs({'X':h},'slow')
    if mode=='polar':return np.column_stack([x[:,1:12],x[:,18:23]])
    if mode=='wrong':
        z=unstack(x[:,12:16]);t=x[:,16:18]
        m=x[:,21:22]
        f2=feature(z,t,Spec(m=2));f3=feature(z,t,Spec(m=3))
        assert np.isin(m,(2.,3.)).all() and np.max(abs(np.where(m==2,f2,f3)-x[:,:12]))<1.e-12
        return np.column_stack([np.where(m==2,f3,f2)[:,1:],x[:,18:23]])
    raise KeyError(mode)

def teach_targets(a,name):
    label=name.partition('_')[0]
    if label=='real':return abs(a['error'][:,:4])
    return a['H'][:,:,{'field':0,'square':1,'first':2}[label]]

def training_sets():
    rows=[]
    for k in TRAIN_KEYS:
        for r in range(4):
            b=bundle(k,r)
            a=load(teacher_file(k,r))
            assert int(a['seed'])==source(k,r) and np.array_equal(a['X'],b['X'])
            rows.append(dict(X=a['X'],H=a['H'],error=b['error']))
    z=join(rows)
    assert len(z['X'])==max(BUDGETS)
    i=np.random.default_rng(PERMUTATION).permutation(len(z['X']))
    return {k:v[i]for k,v in z.items()}

def teach_assign(X,weights):
    p=float(weights['power'])
    assert p==.2
    u=np.maximum(run_net(X,weights),0.)**(1./p)
    assert u.shape==(BATCH,4) and np.isfinite(u).all()
    j,d=optimal(np.column_stack([u,np.zeros(len(X))]),UNIT,BATCH)
    assert UNIT[j].sum()==BATCH and np.isfinite(d)
    return j

def train(worker,total):
    a=training_sets();t0=time.perf_counter()
    tasks=[(n,k,j)for n in BUDGETS for k in TAGS for j in range(N_INIT)]
    for counter,(n,k,j)in enumerate(tasks):
        if counter%total!=worker:continue
        path=teach_path(k,n,j)
        if path.exists():continue
        z=teach_inputs(a,k)[:n]
        y=teach_targets(a,k)[:n]
        i=S0+1000*j
        start=time.perf_counter()
        with warnings.catch_warnings(record=True)as warn:
            warnings.simplefilter('always',ConvergenceWarning)
            u=fit(z,y,i,.2)
        if any(not issubclass(w.category,ConvergenceWarning)for w in warn):raise RuntimeError(str(warn))
        u.update(tag=k,n=n,seed=i,dims=z.shape[1],warn=len(warn),train_time=time.perf_counter()-start)
        assert np.isfinite(u['W0']).all() and u['check']<1.e-8
        dump(path,u)
        print(k,n,j,u['steps'],len(warn),round(time.perf_counter()-t0,3),flush=True)
if __name__=='__main__':train(*map(int,sys.argv[1:]))
