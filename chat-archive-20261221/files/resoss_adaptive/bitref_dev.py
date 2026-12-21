"""Development comparisons. No training or evaluation waveforms are persisted."""
from common import np,time,ROOT,save
import node_graph as ng
import bitref as br
import numba
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

CASES=((5,.06,1.),(10,.06,1.),(5,.06,.5),(10,.06,.5),(5,.015,.5))
DEV=(
    ('base',dict(rounds=6,points=5,speed_method=1)),
    ('fast',dict(rounds=4,points=3,speed_method=1)),
    ('prior',dict(rounds=4,points=3,speed_method=0)),
    ('mix',dict(rounds=4,points=3,speed_method=2)),
    ('mix5',dict(rounds=5,points=5,speed_method=2)),
    ('mix3',dict(rounds=3,points=3,speed_method=3)),
    ('noamp',dict(rounds=4,points=3,speed_method=2,conditional=False)),
    ('laplace',dict(rounds=5,points=3,speed_method=2,ep=False)),
    ('slow',dict(rounds=4,points=3,speed_method=2,micro=False)),
)

def metrics(a,h):
    m=int(a.sum())
    u=rankdata(h)
    auc=(u[a.ravel()>0].sum()-m*(m+1)/2)/(m*(len(u)-m))
    loss=np.logaddexp(0.,-(2.*a-1.)*h)
    return dict(auc=auc,bce=loss.mean(),acc=((h>0.)==a).mean(),std=h.std(),avg=h.mean())

def system(m,u,g,n):
    return ng.graph_system(ng.factors(m,n),ng.factors(u,n),ng.factors(g,n))

def pilot():
    rows=[]
    br.estimate_gram(np.ones((1,12,16)),.06)
    for i,(n,eps,lam) in enumerate(CASES):
        N=384
        seed=1220200000+i*5000
        y,a=ng.simulate(N,n,seed,eps,lam)
        y=np.sign(y.reshape(-1,12,16))
        def append(method,h,us=0.):
            rows.append(dict(case=i,n=n,eps=eps,lam=lam,graphs=N,seed=seed,
                             method=method,micros=us,**metrics(a,h)))
        x=ng.blocks(y,eps)
        H=ng.precision(y,eps)
        s,Q=ng.build(x,n,H)
        append('dft',lam*s)
        append('dft_bp25',ng.edge_posterior(s,.25*Q,lam))
        for name,cfg in DEV:
            start=time.perf_counter()
            m,u,G=br._solve(y,eps,gram=True,**cfg)
            us=1.e6*(time.perf_counter()-start)/len(y)
            s,Q=system(m,u,G,n)
            append(name+'_first',lam*s,us)
            append(name,ng.edge_posterior(s,Q,lam),us)
            if name=='mix':
                for factor in (.7,1.3):append('mix_'+str(factor),ng.edge_posterior(s,Q*factor,lam),us)
        save('bitref_dev',rows)
        print(i,[(r['method'],round(float(r['auc']),4),round(float(r['bce']),5),
             round(float(r['micros']))) for r in rows if r['case']==i and not r['method'].endswith('first')],flush=True)
    for key in sorted(set(row['method'] for row in rows)):
        s=np.array([[r['auc'],r['bce']] for r in rows if r['method']==key])
        print(key,s.mean(0),flush=True)

def pilot_period():
    import bitref_cycle as cycle
    cycle.moments()
    rows=[]
    for i,(n,eps,lam) in enumerate(CASES):
        seed=1220200000+i*5000
        y,a=ng.simulate(384,n,seed,eps,lam)
        y=np.sign(y.reshape(-1,12,16))
        t=time.perf_counter()
        m,u,G=cycle.estimate_gram(y,eps)
        us=1.e6*(time.perf_counter()-t)/len(y)
        s,Q=system(m,u,G,n)
        for f in (0.,.7,1.):
            out=metrics(a,ng.edge_posterior(s,Q*f,lam) if f else lam*s)
            rows.append(dict(case=i,seed=seed,n=n,eps=eps,lam=lam,micros=us,factor=f,**out))
    save('bitref_cycle_dev',rows)

if __name__=='__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=1):
        pilot()
        pilot_period()
