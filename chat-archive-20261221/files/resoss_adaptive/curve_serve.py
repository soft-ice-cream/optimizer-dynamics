"""Deployment/replay for the angular solver. prepare() cannot read the endpoint."""
from curve_learning import *
import gc
ORDINARY=['fixed','lab','hermite','warped','exact']
PRIMARY_SCHEDULE='slow_nn'

def prepare_queries(z,t,d,policy,models):
    if z.shape!=t.shape or z.shape!=(BATCH,2):raise ValueError('Requires 512 states and gain pairs')
    if not d.nu:raise ValueError('Zero-clock designs require a single direct solve')
    X=slow_features(z,t,d)[2]
    w=physics_prior(X)
    total=0;more=0;group=[]
    if policy in ORDINARY:
        lab=(policy=='lab')
        mode=policy if policy in ('exact','hermite')else 'interp'
        if mode=='exact':p=categories(d)[0]
        elif mode=='hermite':p=hermite(d,21)[0]
        elif policy=='warped':p=warped(d,21)
        else:p=knots(d,21,4.5)
        F=encode_many(z,t,d,p,lab)
        group.append((np.arange(len(z)),F,p,mode,lab))
        total+=len(z)*len(p)
        return w,group,total,more
    if policy not in models:raise ValueError('Unknown policy')
    m=models[policy];v=dict(X=X,C=None)
    pts=categories(d)[0][80:241]
    need_probes=policy in ('probe','probe_nn','joint_nn','joint_tree')
    if policy=='micro_nn':
        v['Xp']=physical_features(z,t,d)
        more=len(z)
    if need_probes:
        initial=encode_many(z,t,d,pts[::16])
        v['C']=curvature(initial,pts[::16],d)
        total+=len(z)*11
    s=rank_values(v,policy,m)
    assigned=assign(s,m['counts'])
    for j,n in enumerate(LEVELS):
        ids=np.where(assigned==j)[0]
        if len(ids)==0:continue
        stride=160//(n-1)
        p=pts[::stride]
        if need_probes:
            F=np.empty((len(ids),n,ND))
            mask=np.arange(n)%(16//stride)==0
            F[:,mask]=initial[ids]
            if (~mask).any():
                F[:,~mask]=encode_many(z[ids],t[ids],d,p[~mask])
                total+=len(ids)*(n-11)
        else:
            F=encode_many(z[ids],t[ids],d,p)
            total+=len(ids)*n
        group.append((ids,F,p,'interp',False))
    assert total==len(z)*21 and sum(len(t[0])for t in group)==len(z)
    return w,group,total,more

def evaluate_queries(queries,d,Y):
    w,group,_,_=queries
    v=np.empty((len(Y),8))
    if Y.shape!=(len(w),4):raise ValueError('Endpoint shape')
    for i,F,p,mode,lab in group:
        v[i]=integrate(F,p,d,Y[i],mode,lab)
    ll=physics_log(v,w)
    return guarded(ll[:,None],Y)[:,0]

def expected(a,name,models):
    if name=='exact':return a['ref']
    if name=='fixed':return a['ref']+a['error'][:,1]
    if name in ('lab','warped','hermite'):return a['ref']+a[name]
    p=models[name]
    index=assign(rank_values(a,name,p),p['counts'])
    return a['ref']+a['error'][np.arange(BATCH),index]
def reload(k,r):
    d=DESIGN[k];s=source(k,r)
    z,t=conditions(FRESH,s+15000);z=z[:BATCH];t=t[:BATCH]
    v=load(samplepath(k,r))
    Y=v['Y'][:BATCH]
    data=row(k,r,BATCH)
    return d,z,t,Y,data
def benchmark(what,blocks=3):
    models=policies()
    rng=np.random.default_rng(4094000000)
    jobs=ORDINARY+POLICIES if what=='check'else ['exact','fixed','slow_nn','probe','hermite','warped','raw_nn']
    # Compile the same kernels on a dedicated unrelated short sample.
    st=DESIGN['Q'];z0,t0=conditions(BATCH,4095100000)
    for name in ['slow_nn','joint_tree','micro_nn','hermite','lab','probe']:
        tmp=prepare_queries(z0,t0,st,name,models)
        evaluate_queries(tmp,st,stack(z0))
    table0=[];t0=time.perf_counter()
    for r in range(blocks):
        for k in EXAM:
            d,z,t,Y,a=reload(k,r)
            for name in rng.permutation(jobs):
                gc.collect()
                x=time.perf_counter()
                q=prepare_queries(z,t,d,name,models)
                m=time.perf_counter()
                ll=evaluate_queries(q,d,Y)
                y=time.perf_counter()
                err=abs(ll-expected(a,name,models)).max()
                assert err<1.e-6,(k,r,name,err)
                row0=dict(group=k,r=r,policy=name,batch=BATCH,construction=m-x,integration=y-m,
                         seconds=y-x,ms=1000.*(y-x)/BATCH,nodes=q[2]/BATCH,extra=q[3]/BATCH,error=err)
                table0.append(row0)
                del q
            print(what,k,r,round(time.perf_counter()-t0,1),flush=True)
    save('curve_service_'+what,table0)
def check_algorithms():
    from itertools import combinations_with_replacement as ordered
    g=np.random.default_rng(4098000000)
    rows=[]
    for n in range(2,14):
        r=g.uniform(size=(n,len(UNIT)))
        z,b=solve(r,UNIT,n)
        val=min(sum(r[j,y] for j,y in enumerate(v[::-1]))for v in ordered(range(len(UNIT)),n)if UNIT[list(v)].sum()==n)
        assert abs(b-val)<1.e-11 and z@UNIT==n
        rows.append(dict(n=n,error=abs(b-val),min=b))
    d=FUTURE['V']
    z,t=conditions(8,4098500000)
    x=stack(z)
    o=replace(d,nu=0.)
    direct=query(z,t,o,x,1,mode='exact')
    for mode in ('interp','hermite'):
        assert np.max(abs(query(z,t,o,x,1,mode=mode)-direct))<1.e-9
    assert categories(d,0)[0][0]==0. and np.array_equal(snap(np.ones(2),d,0),np.zeros(2))
    assert np.allclose(query(z,t,d,x,1,mode='exact'),query(z,t,d,x,1,mode='hermite'))
    save('curve_service_dp',rows)
if __name__=='__main__':
    if sys.argv[1]=='dp':check_algorithms()
    else:benchmark(sys.argv[1],int(sys.argv[2]))
