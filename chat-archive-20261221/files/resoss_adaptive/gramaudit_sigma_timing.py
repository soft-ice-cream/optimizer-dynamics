"""Single-thread end-to-end timing for 204-dimensional fixed-feature fitting."""
from common import np,save,time
from gramaudit_sigma_fit import (CASES,FEATS,METHODS,TRAIN,FULL,init,build,
                                 separate_fit,student,predict)
from period_core import draws
from gram_engine import simulate_one

START=3180860000
REPEAT=12


def fit(case,seed,kind):
    K,m,la=case
    W=init(seed+100)
    data=build(K,m,la,W,seed,True,kind)
    return W,separate_fit(data,kind,FEATS['network'])


def main():
    rows=[]
    summary=[]
    kinds=METHODS
    # Warm-up all routines, without counting compilation or first allocations.
    for k in kinds:fit(CASES[0],START+25000,k)
    tic=time.perf_counter()
    for i,(K,m,la) in enumerate(CASES):
        case=CASES[i]
        group=[]
        for j in range(REPEAT):
            seed=START+i*2400+j*120
            order=np.roll(kinds,(i+j)%len(kinds))
            if j>=REPEAT//2:order=order[::-1]
            for method in order:
                t0=time.perf_counter_ns()
                W,v=fit(case,seed,method)
                duration=(time.perf_counter_ns()-t0)*1.e-9
                if method=='a64':best=v.copy()
                assert np.isfinite(v).all()
                group.append(dict(i=i,K=K,m=m,la=la,rep=j,n=TRAIN,seed=seed,
                                  operation='fit_seconds',method=method,value=duration))
            d=draws(TRAIN,K,m,seed+80)
            t=np.random.default_rng(seed+81).uniform(-1.,1.,TRAIN)
            y=simulate_one(d,m,t,la/K,False,False)[0]
            for label in (('network','large') if j%2==0 else ('large','network')):
                t0=time.perf_counter_ns()
                if label=='network':
                    f,g=student(y,m,la,W)
                    pred=la/np.sqrt(K)*(f@best+g)
                else:pred=predict(y,m,la,**FULL)
                duration=(time.perf_counter_ns()-t0)*.001/TRAIN
                assert np.isfinite(pred).all()
                group.append(dict(i=i,K=K,m=m,la=la,rep=j,n=TRAIN,seed=seed,
                                  operation='inference_us',method=label,value=duration))
        rows+=group
        for m0 in (*kinds,'network','large'):
            x=[r for r in group if r['method']==m0]
            assert len(x)==REPEAT
            q=np.quantile([r['value']for r in x],[.25,.50,.75])
            summary.append(dict(i=i,K=K,m=m,la=la,operation=x[0]['operation'],
                                method=m0,n=TRAIN,reps=REPEAT,q25=q[0],median=q[1],q75=q[2]))
        save('gramaudit_sigma_timing',rows)
        save('gramaudit_sigma_timing_summary',summary)
        print(i,round(time.perf_counter()-tic,2),flush=True)


if __name__=='__main__':main()
