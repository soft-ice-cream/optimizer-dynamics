"""A trajectory-free teaching signal built from standardized response errors."""
from curve_cost_report import *
EXTRA_TEST={
 'W':Spec(m=3,K=7,tau=.84,nu=.65,heat=1.1),
 'X':Spec(m=3,K=11,tau=1.16,nu=.65,heat=1.6),
 'Y':Spec(m=2,K=7,tau=.9,nu=.8,heat=1.1),
 'Z':Spec(m=3,K=6,tau=.9,nu=.35,heat=1.25,gamma=(.15,.11),detune=.15)}
def teacher_file(k,r):return ROOT/'curve_teacher_training'/f'{k}_{r:02d}.npz'
def hold_file(k,r):return ROOT/'curve_teacher_hold'/f'{k}_{r:02d}.npz'
def newseed(k,r):return 4150000000+1000000*list(EXTRA_TEST).index(k)+40000*r
@njit
def _price(full,sparse,j,a,p,multi):
    n=full.shape[0];out=np.zeros((n,3))
    w=np.empty(38)
    W=np.empty((4,4));Z=np.empty((4,4));L=np.empty((4,4))
    b=np.empty(4);D=np.empty((4,4))
    for i in range(n):
        for l in range(161):
            y=full[i,l]
            for h in range(38):
                g=0.
                for q in range(j.shape[1]):g+=sparse[i,j[l,q],h]*a[l,q]
                w[h]=g
            ix=8;V=0.;M=0.;C=0.;T=0.;A=0.;B=0.
            for s in range(4):
                for u in range(s):
                    W[s,u]=y[ix];Z[s,u]=w[ix];ix+=1
                W[s,s]=exp(y[ix]);Z[s,s]=exp(w[ix]);ix+=1
                for u in range(s+1):
                    val=1. if s==u else 0.
                    for r in range(u,s):val-=W[s,r]*L[r,u]
                    L[s,u]=val/W[s,s]
                val=0.
                for u in range(s+1):
                    v=0.
                    for r in range(u,s+1):v+=Z[s,r]*L[r,u]
                    D[s,u]=v
                    val+=Z[s,u]*(y[u]-w[u])
                    C+=(v-(1. if s==u else 0.))**2
                M+=val**2
                for u in range(s+1):val+=D[s,u]*y[4+u]
                V+=(val-w[4+s])**2
                B+=(y[4+s]-w[4+s])**2
            for t in range(20):
                A+=multi[t]*y[18+t]**2
                T+=multi[t]*(y[18+t]-w[18+t])**2
            # This is a local response discrepancy, not a bound on a particular log likelihood.
            e=M+V+C+B+T/(6.+A)
            out[i,0]+=p[l]*min(1.,sqrt(e))
            out[i,1]+=p[l]*min(1.,e)
            out[i,2]+=p[l]*min(1.,sqrt(M+C))
    return out

def labels(F,d):
    assert F.shape[1:]==(161,38)
    p=np.exp(categories(d)[1][80:241])
    y=[]
    for stride in (16,8,4,2):
        f=F[:,::stride]
        j,a=weights_interp(f.shape[1],'12')
        y.append(_price(F,np.ascontiguousarray(f),j[80:241],a[80:241],p,MULT))
    return np.stack(y,axis=1)
def check():
    # Independent linear algebra and direct interpolation of the same response coordinates.
    k='X';d=EXTRA_TEST[k];p0=categories(d)[0][80:241];p=np.exp(categories(d)[1][80:241])
    z,t=conditions(15,4145000000)
    F=encode_many(z,t,d,p0)
    h=labels(F,d)
    def matrices(a):
        b=np.zeros(a.shape[:2]+(4,4))
        b[:,:,LOW[:,0],LOW[:,1]]=a[:,:,8:18]
        for k in range(4):b[:,:,k,k]=np.exp(b[:,:,k,k])
        return b
    W=matrices(F)
    rows=[]
    for i,u in enumerate((16,8,4,2)):
        v=F[:,::u];j,a=weights_interp(v.shape[1],'12')
        R=np.einsum('jk,njkd->njd',a[80:241],v[:,j[80:241]])
        Z=matrices(R);A=Z@np.linalg.inv(W)
        b=(Z@(F[:,:,:4]-R[:,:,:4])[:,:,:,None])[:,:,:,0]
        q=b+(A@F[:,:,4:8,None])[:,:,:,0]-R[:,:,4:8]
        x=np.sum((A-np.eye(4))**2,axis=(2,3))+inner(b,b)
        k0=F[:,:,18:];ds=(k0-R[:,:,18:])**2@MULT/(6.+k0**2@MULT)
        e=x+inner(q,q)+np.sum((F[:,:,4:8]-R[:,:,4:8])**2,axis=2)+ds
        y=np.column_stack([np.minimum(1.,s)@p for s in (np.sqrt(e),e,np.sqrt(x))])
        err=np.max(abs(y-h[:,i]))
        assert err<1.e-10
        rows.append(dict(nodes=len(v[0]),error=err))
    save('curve_teacher_check',rows)
    print(rows,flush=True)
def deterministic(k,r):
    path=teacher_file(k,r)
    if path.exists():return
    d=DESIGN[k];s=source(k,r)
    z,t=conditions(HOLD,s+15000)
    z,t=z[:BATCH],t[:BATCH]
    p=categories(d)[0][80:241]
    H=labels(encode_many(z,t,d,p),d)
    x=slow_features(z,t,d)[2]
    assert np.isfinite(H).all()and np.all((H>=0.)&(H<=1.))
    dump(path,dict(seed=s,k=k,r=r,X=x,H=H))
def untouched(k,r):
    path=hold_file(k,r)
    if path.exists():return
    d=EXTRA_TEST[k];s=newseed(k,r)
    z,t=conditions(BATCH,s);p=categories(d)[0]
    q=physical(z,t,*draws(BATCH,d,s+1),d,False)
    y=stack(q['end']);X=slow_features(z,t,d)[2]
    w=physics_prior(X)
    a=encode_many(z,t,d,p)
    ll=lambda b:guarded(physics_log(b,w)[:,None],y)[:,0]
    ref=ll(integrate(a,p,d,y,'exact'))
    f=a[:,80:241]
    C=difficult(f[:,::16],p[80:241:16],d)
    u=np.column_stack([ll(high(f[:,::i],d,y))-ref for i in (16,8,4,2,1)])
    assert np.isfinite(u).all()
    dump(path,dict(seed=s,k=k,r=r,X=X,C=C,error=u,ref=ref,Y=y,sat=q['peak']))
def generate(what,worker,total):
    if what=='dev':groups=TRAIN_KEYS;fn=deterministic;reps=6
    elif what=='test':groups=EXTRA_TEST;fn=untouched;reps=20
    else:raise KeyError(what)
    start=time.perf_counter()
    for i,(k,r)in enumerate((k,r)for r in range(reps)for k in groups):
        if i%total==worker:
            fn(k,r);print(k,r,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:generate(sys.argv[1],*map(int,sys.argv[2:]))
