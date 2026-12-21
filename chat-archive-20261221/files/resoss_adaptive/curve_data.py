"""Separate development controls and held-out solver costs.

Every predictor is a normalized density before looking at the endpoint.
The expensive response fields used for scoring are discarded after each block.
"""
from gate_curve import *
from scipy.special import ndtri
LEVELS=np.array([11,21,41,81,161])
TRAIN_KEYS='IJKLMN'
EXAM='QRSTUV'
def pathcurve(k,r):return ROOT/'curve_data'/f'{k}_{r:02d}.npz'
def warped(d,m,span=4.5):
    # Fixed knots with asymptotic knot density proportional to phi^(1/5).
    sd=sqrt(5.)
    a=ndtr(-span/sd)
    return sd*ndtri(np.linspace(a,1.-a,m))*clock_std(d)
def curvature(F,p,d):
    # Local, design-only proxy for interpolation error at the five odd knots.
    assert F.shape[1]==11
    j,a=indices(p[::2],p[1::2])
    diff=F[:,1::2]-np.einsum('jk,njkd->njd',a,F[:,::2][:,j])
    low=F[:,1::2]
    n,m,q=diff.shape
    W=np.zeros((n,m,4,4))
    W[:,:,LOW[:,0],LOW[:,1]]=low[:,:,8:18]
    U=np.zeros_like(W)
    U[:,:,LOW[:,0],LOW[:,1]]=diff[:,:,8:18]
    for j in range(4):
        W[:,:,j,j]=np.exp(W[:,:,j,j])
        U[:,:,j,j]*=W[:,:,j,j]
    a=inner(diff[:,:,4:8],diff[:,:,4:8])
    b=np.sum((W@diff[:,:,:4,None])**2,axis=(2,3))
    E=U@np.linalg.inv(W)
    c=np.sum(E**2,axis=(2,3))
    v=(low[:,:,18:]**2)@MULT/6.
    e=((diff[:,:,18:]**2)@MULT/6.)/(1.+v)
    w=np.exp(-.5*(p[1::2]/clock_std(d))**2)
    w/=w.sum()
    def project(y):return np.sqrt(np.maximum(y@w,0.))
    return np.column_stack([project(x) for x in (a,b,c,e,a+b+c+e)]+
      [np.sqrt(np.maximum((a+b+c+e).max(1),0.)),v@w,v.max(1)])
def generate(k,r,n,more):
    d=DESIGN[k];s=source(k,r)
    assert d.nu>0.
    dest=pathcurve(k,r)
    if dest.exists():return
    m=load(testpath(k,r)if k in GROUPS else samplepath(k,r))
    assert int(m['seed'])==s
    size=HOLD if k in GROUPS else FRESH
    z,t=conditions(size,s+15000)
    z,t=z[:n],t[:n]
    y=m['Y'][:n];x=m['b']['X'][:n]
    assert abs(stack(z)-x[:,12:16]).max()<1.e-9 and abs(t-x[:,16:18]).max()<1.e-10
    w=physics_prior(x)
    ll=lambda a:guarded(physics_log(a,w)[:,None],y)[:,0]
    ref=ll(m['b']['local'][:n])
    p=categories(d)[0][80:241]
    assert len(p)==161 and abs(p-knots(d,161,4.5)).max()<1.e-11
    F=encode_many(z,t,d,p)
    c=curvature(F[:,::16],p[::16],d)
    errors=[]
    for stride in (16,8,4,2,1):
        pred=integrate(F[:,::stride],p[::stride],d,y)
        errors.append(ll(pred)-ref)
    u=dict(k=k,r=r,n=n,s=s,ref=ref,X=x,C=c,error=np.column_stack(errors),sat=m['peak'][:n])
    if more:
        for method in ('lab','hermite','warped'):
            if method=='warped':
                f=warped(d,21)
                pred=integrate(encode_many(z,t,d,f),f,d,y)
            else:pred=query(z,t,d,y,21,span=4.5,mode='hermite'if method=='hermite'else 'interp',lab=method=='lab')
            u[method]=ll(pred)-ref
    assert all(np.isfinite(v).all() for k,v in u.items()if isinstance(v,np.ndarray))
    dump(dest,u)
def run(what,worker,total):
    if what=='dev':cases=[(k,r,768,False)for r in range(6)for k in TRAIN_KEYS]
    elif what=='test':cases=[(k,r,512,True)for r in range(20)for k in EXAM]
    else:raise KeyError(what)
    t=time.perf_counter()
    for i,(k,r,n,a)in enumerate(cases):
        if i%total==worker:
            generate(k,r,n,a)
            print(what,r,k,round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
