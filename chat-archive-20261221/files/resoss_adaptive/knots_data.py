"""Predefined unseen designs, randomized presentation, no optimization on tasks B1-B5."""
from knots_select import *
from gate_curve import _integrate
B_DESIGN={
 'B1':Spec(m=3,K=7,tau=.83,nu=.74,heat=1.15),
 'B2':Spec(m=3,K=12,tau=1.18,nu=.86,heat=1.45),
 'B3':Spec(m=2,K=9,tau=1.05,nu=.95,heat=1.05),
 'B4':Spec(m=3,K=5,tau=.65,nu=.85,heat=1.35),
 'B5':Spec(m=3,K=10,tau=1.,nu=pi/5.4,heat=1.20)}
B_KEYS=list(B_DESIGN)
OPTIONS=K_METHODS+('extra','local','kernel')
def B_file(k,r):return ROOT/'knots_hold'/f'{k}_{r:02d}.npz'
def B_seed(k,r):return 4260000000+B_KEYS.index(k)*1000000+r*40000

@lru_cache(maxsize=1024)
def deploy_weight(d,n,k):
    j,W=stencil(d,n,k)
    x,lp=categories(d)
    # Convex linear interpolation or clamping, in actual angular coordinates.
    p=x[j]
    z=np.clip(x,p[0],p[-1])
    lo=np.clip(np.searchsorted(p,z)-1,0,n-2)
    t=(z-p[lo])/(p[lo+1]-p[lo])
    P=np.zeros_like(W)
    P[np.arange(len(z)),lo]=1.-t
    P[np.arange(len(z)),lo+1]=t
    D=W-P
    W=P+D/np.maximum(1.,np.sum(abs(D),1,keepdims=True)/5.)
    assert np.max(abs(W.sum(1)-1.))<1.e-7 and np.max(np.sum(abs(W),1))<=6.+1.e-8
    assert np.max(abs(W[j]-np.eye(n)))<1.e-8
    return j,np.tile(np.arange(n,dtype=np.int64),(len(x),1)),np.ascontiguousarray(W)
def interp_log(f,d,y,k):
    _,idx,a=deploy_weight(d,f.shape[1],k)
    x,p=categories(d)
    v=_integrate(np.ascontiguousarray(f),idx,a,phase_rotation(x,d,False),p,y,MULT,CUBIC)
    if not np.isfinite(v).all():raise ArithmeticError('response')
    return v
def node_ids(d,n,k):
    if n>21 or k in ('local','kernel'):return np.arange(80,241,160//(n-1))
    return deploy_weight(d,n,k)[0]
def value(f,d,y,k,par):
    if f.shape[1]>21 or k in ('local','kernel'):return decide_field(f,d,y,'kernel' if k=='kernel'else 'local',par)
    return interp_log(f,d,y,k)
def evaluate_all(z,t,d,y,par):
    p=categories(d)[0]
    X=slow_features(z,t,d)[2]
    w=physics_prior(X)
    ll=lambda v:guarded(physics_log(v,w)[:,None],y)[:,0]
    a=encode_many(z,t,d,p)
    ref=ll(integrate(a,p,d,y,'exact'))
    C=difficult(a[:,80:241:16],p[80:241:16],d)
    x=np.empty((len(z),len(OPTIONS),5))
    for l,n in enumerate(LEVELS):
        if n>21:
            x[:,:,l]=(ll(high(a[:,80:241:160//(n-1)],d,y))-ref)[:,None]
            continue
        for i,k in enumerate(OPTIONS):
            j=node_ids(d,int(n),k)
            u=value(a[:,j],d,y,k,par)
            x[:,i,l]=ll(u)-ref
    assert np.isfinite(x).all() and np.isfinite(ref).all()
    assert np.allclose(x[:,OPTIONS.index('extra'),0],x[:,OPTIONS.index('uniform'),0],rtol=1.e-7,atol=1.e-10)
    return dict(X=X,C=C,ref=ref,err=x)
def generate_b(k,r):
    file=B_file(k,r)
    if file.exists():return
    d=B_DESIGN[k];s=B_seed(k,r)
    z,a,d0=observed(d,s)
    par=parameters()
    rows=[evaluate_all(z,a[:,j],d,d0['Y'],par)for j in (0,1)]
    dump(file,dict(k=k,r=r,seed=s,methods=np.array(OPTIONS),**d0,
         **{u:np.stack([m[u] for m in rows],1)for u in rows[0]}))
def jobs(w,n):
    t=time.perf_counter()
    for i,(k,r)in enumerate((k,r)for r in range(20)for k in B_KEYS):
        if i%n==w:
            generate_b(k,r)
            print(k,r,round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='design':
        save('knots_design_b',design_summary(B_DESIGN,True))
    else:jobs(*map(int,sys.argv[1:]))
