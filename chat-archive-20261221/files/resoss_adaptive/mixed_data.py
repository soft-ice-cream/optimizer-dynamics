"""Confirmation under new continuous design draws with a fixed per-tier rule."""
from knots_report import *
C_KEYS=('C1','C2','C3','C4')
MIXES=('risk','uniform','tilt','local','kernel')
def draw_designs(r):
    g=np.random.default_rng(4320000000+100000*r)
    a=int(g.integers(5,9));b=int(g.integers(9,13))
    t=float(g.uniform(.61,.85));u=float(g.uniform(1.06,1.21))
    h=float(g.uniform(1.,1.5))
    s=float(g.uniform(.70,.95));v=float(g.uniform(.35,.55))
    return {'C1':Spec(m=3,K=a,tau=t,nu=s,heat=h),'C2':Spec(m=3,K=b,tau=u,nu=s,heat=h),
            'C3':Spec(m=2,K=b,tau=u,nu=s,heat=h),'C4':Spec(m=3,K=b,tau=u,nu=v,heat=h)}
def c_seed(k,r):return 4330000000+C_KEYS.index(k)*1000000+40000*r
def c_path(k,r):return ROOT/'mixed_hold'/f'{k}_{r:02d}.npz'
def mixed_scores(z,t,d,y,par):
    x=slow_features(z,t,d)[2]
    p=categories(d)[0]
    w=physics_prior(x)
    ll=lambda v:guarded(physics_log(v,w)[:,None],y)[:,0]
    f=encode_many(z,t,d,p)
    ref=ll(integrate(f,p,d,y,'exact'))
    c=difficult(f[:,80:241:16],p[80:241:16],d)
    e=np.empty((BATCH,len(MIXES),5))
    for i,n in enumerate(LEVELS):
        if n>21:
            e[:,:,i]=(ll(high(f[:,80:241:160//(n-1)],d,y))-ref)[:,None]
        else:
            for q,h in enumerate(MIXES):
                j=node_ids(d,int(n),h)
                e[:,q,i]=ll(value(f[:,j],d,y,h,par))-ref
    assert np.isfinite(e).all() and np.isfinite(ref).all()
    return dict(X=x,C=c,ref=ref,err=e)
def new_case(k,r):
    path=c_path(k,r)
    if path.exists():return
    d=draw_designs(r)[k]
    s=c_seed(k,r)
    z,t,a=observed(d,s)
    u=parameters()
    rows=[mixed_scores(z,t[:,j],d,a['Y'],u)for j in range(2)]
    dump(path,dict(k=k,r=r,seed=s,m=d.m,K=d.K,tau=d.tau,nu=d.nu,heat=d.heat,methods=np.array(MIXES),**a,
             **{v:np.stack([q[v]for q in rows],1)for v in rows[0]}))
if __name__=='__main__':
    w,n=map(int,sys.argv[1:])
    start=time.perf_counter()
    for i,(k,r)in enumerate((k,r)for r in range(20)for k in C_KEYS):
        # Rotating the worker phase evens out short and long designs.
        if (i+r)%n==w:
            new_case(k,r);print(k,r,round(time.perf_counter()-start,2),flush=True)
