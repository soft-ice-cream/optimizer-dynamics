"""Independent evaluation of the centered readout in vulnerable windows."""
from gram_safe import *
from gram_budget import moment
from gram_engine import sample,simulate_one
from period_store import dump,load
CASES=[(K,m,la)for K,la in ((12,.0003),(12,.1),(12,1.),(12,8.64),(48,1.),(48,8.64))for m in (1,2,3)]
REF=('adaptive','T','analytic','T_shrink','relative')
KEYS=('safe',*REF,'soft','strong')
REPS=64
SIZES=(128,1024)
def path(i,u):
    return ROOT/'gram_safe_runs'/f'case_{i}_{u}.npz'
def seed(i,u):
    return 3210000000+2000000*i+20000*u
def joint(z,ref,prior):
    M,B=matrix(*z,ref)
    s,t=z[:2]
    v=solve(M.mean(0),B.mean(0),ref)
    w=solve(s.mean(0),t.mean(0),ref)
    Q,v0=factors(ref,prior)
    def direct(x,h=0):
        return x,dict(hit=h,mine=0.,rho=1.,noise=0.,strength=0.,shift=abs(x-v0).max())
    d=dict(adaptive=direct(v[0],v[1]),T=direct(w[0],w[1]),analytic=direct(v0),
           T_shrink=centered(s,t,ref,prior))
    for name,k in zip(('safe','relative','soft','strong'),(2.,0.,.5,4.)):
        d[name]=centered(M,B,ref,prior,kappa=k)
    names=list(d['adaptive'][1])
    return np.stack([d[k][0]for k in KEYS]),np.array([[d[k][1][a]for a in names] for k in KEYS]),np.array(names)
def one(i,u):
    K,m,la=CASES[i]
    start=seed(i,u)
    z=[moment('adaptive',K,m,la,128,start+j)for j in range(8)]
    inputs=[np.concatenate(x)for x in zip(*z)]
    ref,prior=law(K,m,la)
    W=[];A=[]
    for n in SIZES:
        v,ds,stats=joint([x[:n]for x in inputs],ref,prior)
        W.append(v);A.append(ds)
    b=la/np.sqrt(K)
    W=np.stack(W)
    w=W.reshape(-1,5).T
    vals=[]
    for j in range(32):
        d,t=sample(128,K,m,start+100+j)
        xp,xa=[feature(simulate_one(d,m,r*t,la/K,False,False)[0],m)for r in (1.,-1.)]
        p=b*(xp@w);a=b*(xa@w)
        gain=lambda p,a:t[:,None]*(p-a)-.5*(p*p+a*a)
        raw=gain(p,a)
        clip=gain(np.clip(p,-1.,1.),np.clip(a,-1.,1.))
        off=.5*((abs(p)>1.).astype(float)+(abs(a)>1.).astype(float))
        vals.append(np.stack([raw,clip,off],-1).mean(0))
    data=np.stack(vals).mean(0).reshape(len(SIZES),len(KEYS),3)
    if not np.isfinite(data).all():raise ArithmeticError
    return dict(i=i,u=u,seed=start,K=K,m=m,la=la,w=W,a=np.stack(A),names=np.array(KEYS),stats=stats,measures=data)
def run(worker=0,total=1):
    for u in range(REPS):
        start=time.perf_counter()
        for i in range(len(CASES)):
            if (i+u)%total!=worker or path(i,u).exists():continue
            dump(path(i,u),one(i,u))
        print(u,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
