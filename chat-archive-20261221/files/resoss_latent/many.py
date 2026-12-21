"""Variance reduction for the three-step closure diagnostic. New draws."""
from compose import *
def estimate(y):
    # y: n x repeats x 2 x 6. No self-products.
    d=y[:,:,0]-y[:,:,1]
    m=d.shape[1]
    linear=((d.sum(1)**2).sum(1)-(d*d).sum((1,2)))/(m*(m-1))
    def K(i,j):
        z=y[:,:,None,i,:]-y[:,None,:,j,:]
        k=np.exp(-.5*(z*z).sum(-1)/1.5**2)
        return (k.sum((1,2))-np.trace(k,axis1=1,axis2=2))/(m*(m-1))
    out=K(0,0)+K(1,1)-2*K(0,1)
    return linear.mean(),out.mean()
def group(c,r,n=96,m=16):
    seed0=seed(c,r,5)
    z=start(n,np.random.default_rng(seed0))
    rows=[]
    for j,(name,cols) in enumerate(SUBSETS.items()):
        g=np.random.default_rng(seed0+1+j)
        u=lift(np.repeat(z,m,axis=0),cols,g)
        x,_=evolve(u[:,None,:],c,g)
        x=np.repeat(x,2,axis=1)
        for _ in range(2):
            x[:,1]=lift(x[:,1],cols,g)
            x,_=evolve(x,c,g)
        y=energy(x).reshape(n,m,2,6)
        v,k=estimate(y)
        test=estimate(y[:,:2])
        a,b,d,e=[y[:,i,j] for i in range(2)for j in range(2)]
        w=np.eye(6)
        f,_,p=paired(a,b,d,e,w)
        assert np.max(abs(np.array(test)-2*np.array([f,p])))<1e-11
        rows.append(dict(case=c,r=r,keep=name,n=n,repeats=m,mean_error2=v,rbf_error2=k))
    return rows
def calc(j,n):
    rows=[];t=time.perf_counter()
    for r in range(j,R,n):
        for c in CASES:rows+=group(c,r)
        print(r,round(time.perf_counter()-t,1),flush=True)
    put('many_part'+str(j),rows)
def summary():
    raw=load_parts('many',4)
    assert len(raw)==len({(x['case'],x['keep'],x['r'])for x in raw})==400
    rows=[]
    for c in CASES:
        for k in ('mean_error2','rbf_error2'):
            for h in SUBSETS:
                q=[float(r[k])for r in raw if r['case']==c and r['keep']==h]
                assert len(q)==20
                m,l,u=interval(q)
                rows.append(dict(case=c,metric=k,keep=h,mean=m,low=l,high=u))
                print(c,k,h,*[round(a,6)for a in (m,l,u)])
    put('many_means',rows)
if __name__=='__main__':
    if sys.argv[1]=='report':summary()
    else:calc(*map(int,sys.argv[1:]))
