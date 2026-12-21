"""Single-thread label generation costs and paired development diagnostics.

No classifier or power claims. Tests nested Gaussian projections using the same
empty physical records, including the independent boundary-conditioned baseline.
"""
from common import np,time,save,record
import period_core as pc
import period_global as pg
import period_global_second as ps
import period_exact as pe
import period_global_check as pcheck
import numba,platform,sys

def bench():
    numba.set_num_threads(1)
    pcheck.check()
    rows=[];parts=[];summary=[]
    warm=pc.draws(8,12,3,1450410000)
    fns=[('core_all',pc.physical),('boundary',pe.labels),
         ('global1',pg.labels),('global12',ps.labels)]
    for key,fn in fns:fn(warm,3)
    record('period_global_machine',dict(python=sys.version,numpy=np.__version__,numba=numba.__version__,
        threads=numba.get_num_threads(),platform=platform.platform(),processor=platform.processor()))
    g=np.random.default_rng(1450411000)
    batch=256
    for m in (1,2,3):
        for K,reps in ((12,16),(24,4),(48,4)):
            collect={key:[] for key in ('path','boundary','global')}
            for j in range(reps):
                seed=1450500000+100000*m+100*K+j
                d=pc.draws(batch,K,m,seed)
                run={}
                for index in g.permutation(len(fns)):
                    key,fn=fns[index]
                    start=time.perf_counter();c0=time.process_time()
                    out=fn(d,m)
                    cpu=time.process_time()-c0
                    elapsed=time.perf_counter()-start
                    run[key]=out
                    rows.append(dict(m=m,K=K,rep=j,n=batch,seed=seed,method=key,
                        ms_per_record=1000*elapsed/batch,ms_cpu_per_record=1000*cpu/batch))
                y,q,_=run['core_all']
                base=run['boundary'];z=run['global12']
                err=max(abs(run['global1']-z[:,0]).max(),abs(q[:,4,0]-base[:,0]).max())
                if err>1.e-7:raise ArithmeticError('Score cross-check failed.')
                for key,a in [('path',q[:,0]),('boundary',base),('global',z)]:
                    collect[key].append(a)
            obs={k:np.concatenate(a) for k,a in collect.items()}
            for order in (0,1):
                z=obs['global'][:,order]
                for ref in ('path','boundary'):
                    x=obs[ref][:,order]
                    diff=x-z
                    orth=z*diff
                    sq=diff**2
                    # Nested projections imply E[z*(x-z)]=0. The second
                    # estimator uses that identity before taking a ratio.
                    ratio=(z@z)/(x@x)
                    frac=(z@z)/(z@z+diff@diff)
                    err=z**2-frac*(z**2+sq)
                    se=err.std(ddof=1)/np.sqrt(len(z))/np.mean(z**2+sq)
                    parts.append(dict(m=m,K=K,order=order+1,reference=ref,n=len(z),
                              mean=z.mean(),var=z.var(ddof=1),refvar=x.var(ddof=1),
                              ratio=ratio,nested_ratio=frac,nested_ratio_se=se,drop=sq.mean(),
                              orth=orth.mean(),orth_se=orth.std(ddof=1)/np.sqrt(len(z))))
            t=dict(m=m,K=K,n=batch*reps)
            for name,fn in fns:
                seq=[a['ms_per_record'] for a in rows if a['m']==m and a['K']==K and a['method']==name]
                t[name]=np.median(seq)
            summary.append(t)
            save('period_global_timing',rows);save('period_global_timing_summary',summary)
            save('period_global_variance',parts)
            print(t,[(x['reference'],x['order'],round(float(x['nested_ratio']),3)) for x in parts[-4:]],flush=True)
if __name__=='__main__':bench()
