"""Direct three-interval transition vs. iterated uniform lifts. No predictors."""
from restarts import SUBSETS,angle,paired
from system6 import *
from summaries import load_parts,interval

def lift(z,cols,rng):
    # Each row gets a fresh uniform assignment on the fiber of the coarse state.
    v=rng.uniform(-np.pi,np.pi,z.shape)
    for j in cols:v[:,j]=2*v[:,0]+np.angle(phase(z,j))
    y=np.abs(z)*np.exp(1j*v)
    assert np.max(abs(energy(y)-energy(z)))<1.e-12
    for j in cols:assert np.max(abs(angle(y,j)-angle(z,j)))<1.e-12
    return y

def trial(case,r,n=96):
    initial=seed(case,r,3)
    z=start(n,np.random.default_rng(initial))
    rows=[]
    for j,(name,cols) in enumerate(SUBSETS.items()):
        out=[]
        for b in range(2):
            rng=np.random.default_rng(initial+1+10*j+b)
            u=lift(z,cols,rng)
            x,_=evolve(u[:,None,:],case,rng)
            x=np.repeat(x,2,axis=1)
            for _ in range(2):
                x[:,1]=lift(x[:,1],cols,rng)
                x,_=evolve(x,case,rng)
            out.extend([energy(x[:,0]),energy(x[:,1])])
        w=np.random.default_rng(1837).standard_normal((48,10))[:,:6]/1.5
        m,t,k=paired(*out,w)
        rows.append(dict(case=case,r=r,keep=name,n=n,mean_error2=2*m,trig_error2=2*t,rbf_error2=2*k))
    return rows

def run(w,n):
    a=[];t=time.perf_counter()
    for r in range(w,R,n):
        for c in CASES:a+=trial(c,r)
        print(r,round(time.perf_counter()-t,1),flush=True)
    put('compose_part'+str(w),a)
def report():
    raw=load_parts('compose',4)
    assert len(raw)==len({(x['case'],x['keep'],x['r'])for x in raw})==400
    rows=[]
    for c in CASES:
        for k in ('mean_error2','trig_error2','rbf_error2'):
            for h in SUBSETS:
                q=[float(r[k]) for r in raw if r['case']==c and r['keep']==h]
                assert len(q)==20
                m,l,u=interval(q)
                rows.append(dict(case=c,metric=k,keep=h,mean=m,low=l,high=u))
                if k=='mean_error2':print(c,h,*[round(a,5)for a in (m,l,u)])
    put('compose_means',rows)
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:run(*map(int,sys.argv[1:]))
