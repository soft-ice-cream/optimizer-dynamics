"""Prospective comparisons for Fourier-conditioned angular reconstruction."""
from wave_kernel import *
from orbit_form import alternative
FINAL_DESIGN={
  'A1':Spec(m=3,K=9,tau=.93,nu=.70,heat=1.25),
  'A2':Spec(m=3,K=11,tau=1.14,nu=.90,heat=1.30),
  'A3':Spec(m=2,K=10,tau=1.20,nu=.85,heat=1.20),
  'A4':Spec(m=3,K=6,tau=.67,nu=.95,heat=.90),
  'A5':Spec(m=3,K=8,tau=.90,nu=pi/(5.4*sqrt(.90)),heat=1.10)}
A_KEYS=list(FINAL_DESIGN)
def wave_path(k,r):return ROOT/'wave_hold'/f'{k}_{r:02d}.npz'
def new_seed(k,r):return 4210000000+A_KEYS.index(k)*1000000+r*40000
def observed(d,s):
    z,t=conditions(BATCH,s)
    y=physical(z,t,*draws(BATCH,d,s+1),d,False)
    u,j,h=alternative(t,s)
    assert abs(alternative(u,s)[0]-t).max()<1.e-12
    f=np.random.default_rng(s+2).integers(2,size=BATCH)
    a=np.stack([t,u],axis=1)
    a=a[np.arange(BATCH)[:,None],np.column_stack([f,1-f])]
    assert np.array_equal(a[np.arange(BATCH),f],t)
    return z,a,dict(Y=stack(y['end']),position=f,peak=y['peak'],step=h,coordinate=j)
def evaluate(z,t,d,y,par):
    X=slow_features(z,t,d)[2]
    p=categories(d)[0]
    w=physics_prior(X)
    F=encode_many(z,t,d,p)
    ll=lambda q:guarded(physics_log(q,w)[:,None],y)[:,0]
    ref=ll(integrate(F,p,d,y,'exact'))
    f=F[:,80:241];g=f[:,::16]
    C=difficult(g,p[80:241:16],d)
    assert abs(amp(g)-C[:,8]).max()<1.e-10
    scores=np.empty((BATCH,len(SPLITS),len(LEVELS)))
    for i,stride in enumerate([16,8,4,2,1]):
        v=np.ascontiguousarray(f[:,::stride])
        if i>1:
            scores[:,:,i]=(ll(high(v,d,y))-ref)[:,None]
            continue
        plain=ll(high(v,d,y))-ref
        scores[:,0,i]=plain
        amps=amp(v)
        for j,k in enumerate(SPLITS[1:],1):
            param,cut=par[k]
            score=ll(predict_field(v,d,y,k,param))-ref
            scores[:,j,i]=np.where(amps>cut,plain,score)
    assert np.isfinite(scores).all() and np.isfinite(ref).all()
    return dict(X=X,C=C,ref=ref,err=scores)
def wave_case(k,r):
    path=wave_path(k,r)
    if path.exists():return
    d=FINAL_DESIGN[k];s=new_seed(k,r)
    z,a,data=observed(d,s);par=parameters()
    rows=[evaluate(z,a[:,i],d,data['Y'],par)for i in range(2)]
    dump(path,dict(k=k,r=r,seed=s,methods=np.array(SPLITS),
        params=np.array([par[k]for k in SPLITS]),**data,**{u:np.stack([m[u]for m in rows],1)for u in rows[0]}))
def wave_worker(w,n):
    start=time.perf_counter()
    for i,(k,r)in enumerate((k,r)for r in range(20)for k in A_KEYS):
        if i%n==w:
            wave_case(k,r)
            print(k,r,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':wave_worker(*map(int,sys.argv[1:]))
