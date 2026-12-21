"""Matched score and time comparisons with explicit bounded posterior fields."""
from common import np,time,save,record
import platform,sys,numba,hashlib
from pathlib import Path
import period_bounded as bd
import period_flow_fast_bounded as fast
import period_core as pc
import period_shift as ps

def bench():
    numba.set_num_threads(1)
    hashes=lambda:{mod.__name__:hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
                   for mod in (pc,bd,fast,ps)}
    hashes0=hashes()
    rng=np.random.default_rng(1456500000)
    d=pc.draws(4,12,3,1456500001)
    for fn in (fast.labels,bd.labels):fn(d,3,.1)
    rows=[];summary=[]
    for K in (12,48):
        for m in (1,2,3):
            for stress in (0,1):
                group=[]
                for j in range(12):
                    n=256
                    seed=1456500000+m*100000+1000*K+100*stress+j
                    d=pc.draws(n,K,m,seed)
                    gen=np.random.default_rng(seed+40)
                    if stress:
                        d[0][:]=gen.choice([-1.,1.],(n,2))*gen.uniform(4.01,5.3,(n,2))
                    t=np.tile(np.array([0.,.2,.5,.8]),n//4)*gen.choice([-1.,1.],n)
                    vals=[]
                    for i in rng.permutation(2):
                        f=(fast.labels,bd.labels)[i]
                        start=time.perf_counter()
                        out=f(d,m,t)
                        vals.append((i,out,(time.perf_counter()-start)*1000./n))
                    (_, (y,a,peak),u),(_, (y0,b,q),v)=sorted(vals,key=lambda x:x[0])
                    row=dict(K=K,m=m,seed=seed,stress=stress,n=n,fast_ms=u,original_ms=v,
                             speedup=v/u,observed_error=np.max(abs(y-y0)),peak_error=np.max(abs(q-peak)),
                             max_peak=q.max(),saturated=int((q>4.).sum()))
                    for name in a:
                        val=abs(a[name]-b[name])
                        row[name]=val.max()
                        row[name+'_scaled']=(val/(1.+abs(b[name]))).max()
                    if max(row[k] for k in row if k.endswith('_scaled'))>1.e-7:raise ArithmeticError(row)
                    rows.append(row);group.append(row)
                s=dict(m=m,K=K,stress=stress,n=sum(r['n']for r in group),
                       saturated=sum(r['saturated']for r in group),max_peak=max(r['max_peak']for r in group),
                       fast_ms=np.median([r['fast_ms']for r in group]),
                       original_ms=np.median([r['original_ms']for r in group]),
                       speedup=np.median([r['speedup']for r in group]))
                for key in ('observed_error','peak_error','path','force','clock','force_clock',
                            'path_scaled','force_scaled','clock_scaled','force_clock_scaled'):
                    s[key]=max(r[key]for r in group)
                summary.append(s)
                print(K,m,stress,s['saturated'],s['observed_error'],s['force_scaled'],
                      s['clock_scaled'],round(s['speedup'],2),flush=True)
                save('period_global_flow_bounded_cost',summary)
                save('period_global_flow_bounded_batches',rows)
    record('period_global_flow_bounded_meta',dict(python=sys.version,numpy=np.__version__,
          numba=numba.__version__,platform=platform.platform(),threads=numba.get_num_threads(),
          hashes=hashes0,unchanged=hashes()==hashes0))
if __name__=='__main__':bench()
