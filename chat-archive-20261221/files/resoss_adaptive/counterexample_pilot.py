"""Independent development pilot for terminal-window weighting of the clock shift."""
from common import *
from period_core import S,draws,TAU
from period_shift import mask,clock_stats
import period_tangent_resonant as old
import period_tangent_bound as tangent
import period_flow_fast_bounded as fused
import counterexample_window as win

def evaluate(d,m,t,tau,full=True):
    tables={};cost={}
    start=time.perf_counter()
    y,loc,pk=old.labels(d,m,t,tau)
    cost['original']=(time.perf_counter()-start)/len(t)
    out={'path':loc['path'],'thermal':loc['force'],'original':loc['force_clock']}
    start=time.perf_counter()
    f,raw,heat,coef,peak=fused.parts(d,m,t,tau)
    cost['fused']=(time.perf_counter()-start)/len(t)
    assert np.max(abs(f-y))<1.e-8
    assert np.max(abs(heat-loc['force']))<1.e-7
    for name,opt in [('window',dict()),('plain',dict(anchor=False)),('ramp',dict(mode='ramp'))]:
        if not full and name!='window':continue
        start=time.perf_counter()
        y1,rr,pk1=win.labels(d,m,t,tau,**opt)
        cost[name]=(time.perf_counter()-start)/len(t)
        out[name]=rr['force_clock']
        assert np.array_equal(y1,y) and np.array_equal(pk1,pk) and np.array_equal(rr['force'],loc['force'])
        start=time.perf_counter()
        v=win.direction(d,m,y,tau,period=True,**opt)[...,0]
        cost[name+'_p']=(time.perf_counter()-start)/len(t)
        out[name+'_p']=heat+np.einsum('nki,nki->n',coef,v)
    start=time.perf_counter()
    q,x=tangent.generate(d,m,t,tau,mode='all')
    cost['all']=(time.perf_counter()-start)/len(t)
    out['all']=x
    np.testing.assert_array_equal(y,q)
    return out,cost

def pilot():
    for m in (1,3,2):
        a=draws(3,12,m,1851000000+m)
        evaluate(a,m,np.array([0.,-.8,.8]),TAU)
        print(m,'compiled',flush=True)
    rows=[]
    for m in (3,2,1):
        K=12
        for b in range(12):
            seed=1851000000+m*100000+b
            d=draws(256,K,m,seed)
            t=np.random.default_rng(seed+5000).uniform(-.8,.8,256)
            z,cost=evaluate(d,m,t,TAU)
            for key,v in z.items():
                rows.append(dict(m=m,K=K,b=b,seed=seed,n=len(v),method=key,
                           moment=float(np.mean(v*v)),delta=float(np.mean(v*v-z['original']**2)),
                           diff=float(np.mean((v-z['all'])**2)),sec=cost.get(key,0.),fused=cost['fused']))
        for key in z:
            w=np.array([[a[k] for k in ['moment','delta','diff','sec']] for a in rows if a['m']==m and a['method']==key])
            print(m,key,'mean %.6f delta %.6f +- %.6f gap %.6f μs %.1f'%(
                  w[:,0].mean(),w[:,1].mean(),w[:,1].std(ddof=1)/np.sqrt(len(w)),w[:,2].mean(),1.e6*np.median(w[:,3])),flush=True)
        save('counterexample_pilot',rows)
if __name__=='__main__':pilot()
