"""Coupled physical observations, parameter tangent and context-free Gaussian path."""
from common import *
from gram_engine import sample,simulate_one,AMP
from gram_sensor import gaussian,mask,law,feature
# Physical simulation dependencies are local to batch().
from mixture_limit import prior_posterior_moments
from period_store import load,dump
PILOT=[(K,m,la)for K,la in ((12,.03),(12,.36),(12,1.),(12,8.64),(48,.1),(48,1.),(48,8.64),(192,.1))
       for m in (1,3)]
def batch(n,K,m,la,seed,train=True,expert=False):
    from rbtheta import posterior
    tau=la/K
    d,t=sample(n,K,m,seed)
    y,dy,h=simulate_one(d,m,t,tau,train,train)
    z=simulate_one(d,m,-t,tau,False,False)[0]
    out=dict(y=y,t=t,ant=z)
    if train:
        u,w=posterior(np.column_stack([h[:,0]+AMP*t*h[:,1],-h[:,1]]),AMP,32)
        x,_,I,*rest=gaussian(d,m,la)
        out.update(dy=dy,rb=(w*u).sum(1),x=x,V=d[6]**2,proxy=I,D=d[2]*d[3],v=d[5],shared=mask(d))
    else:
        M,B=law(K,m,la)
        W=np.linalg.solve(M,B)*la/np.sqrt(K)
        def base(y):
            r=[feature(y,m)@W]
            if expert:
                r.append(prior_posterior_moments(y,m,tau,estimator='band')[0]/AMP)
            return np.stack(r,1)
        out.update(pre=base(y),post=base(z))
    return out
def assemble(n,K,m,la,seed,train,expert=False):
    size=2**int(np.log2(min(n,256,16384//K)))
    assert n%size==0
    data=[batch(size,K,m,la,seed+j,train,expert) for j in range(n//size)]
    rows={k:np.concatenate([v[k] for v in data]) for k in data[0]}
    if not all(np.isfinite(q).all()for q in rows.values()):raise ArithmeticError
    return dict(**rows,K=K,m=m,la=la,seed=seed)
def pilot_path(i):
    return ROOT/'modalnet_cache'/f'dev_{i:02d}.npz'
def study(i):
    K,m,la=PILOT[i]
    s=3260000000+i*80000
    train=assemble(8192,K,m,la,s,True,False)
    test=assemble(8192,K,m,la,s+20000,False,True)
    return dict(train=train,test=test)
def dev(worker=0,total=1):
    for i in range(len(PILOT)):
        if i%total!=worker or pilot_path(i).exists():continue
        start=time.perf_counter()
        data=study(i)
        dump(pilot_path(i),data)
        print(i,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':dev(*map(int,sys.argv[1:]))
