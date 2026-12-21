"""Exploratory observation-only comparisons. Independent of formal tests."""
from common import np,save,time
import ends_audit_direct as direct
from ends_data import external,endpoints
from ends_features import AMP,geometry
from ends_fit import score
from period_core import draws

CASES=[(3,12,c)for c in (.0003,.01,.03,.1,.36,1.,8.64)]+[(3,48,c)for c in (.03,.1,.36,1.)]
CASES.extend((1,K,c)for K,c in [(12,.03),(12,.36),(12,1.),(48,.1)])
CONFIGS={
    'cart':dict(chart='cartesian'),
    'polar':{},
    'moving':dict(chart='moving'),
    'smooth':dict(chart='moving',smooth=2),
    'fixed':dict(sensor=0),
    'clock_only':dict(thermal=1,clock=1),
    'cheap':dict(thermal=1,clock=2,sensor=5),
    'fast':dict(thermal=1,clock=1,sensor=3),
    'slow':dict(thermal=2,clock=3,sensor=13),
    'prior':dict(boundary=False),
    'nodrift':dict(drift=False),
    'uniform':dict(adaptive=False),
}

def sample(i,u=0,n=512):
    m,K,c=CASES[i]
    tau=c/K;b=tau*np.sqrt(K)
    seed=2500100000+i*10000+u*100
    data=draws(n,K,m,seed)
    dst=endpoints(data,m,tau,features=False)
    y=np.concatenate([dst['yp'],dst['yn']])
    return y,dst,seed,m,K,c,tau,b

def explore(reps=1):
    rows=[]
    for i in range(len(CASES)):
        for u in range(reps):
            y,dst,seed,m,K,c,tau,b=sample(i,u)
            for name in ('mixed','external',*CONFIGS):
                t=time.perf_counter()
                if name=='mixed':p=AMP*b*geometry(y,m,tau)['mixed']
                elif name=='external':p=external(y,m,tau)
                else:p=direct.predict(y,m,tau,**CONFIGS[name])
                elapsed=time.perf_counter()-t
                vals=score(*np.split(p,2),dst,(AMP*b)**2,True)
                rows.append(dict(i=i,m=m,K=K,c=c,seed=seed,name=name,seconds=elapsed,**vals))
            save('ends_audit_dev',rows)
            r=[x for x in rows if x['seed']==seed]
            print(i,m,K,c,' '.join(f"{x['name']} {x['gain']:.3f}" for x in r),flush=True)
if __name__=='__main__': explore()
