"""Paired development-only moments for clock/force/linearized corrections."""
from common import np,save,record,time
import numba,hashlib
from pathlib import Path
import period_core as pc
import period_shift as ps
import period_flow_kernel as pf
import period_flow_fast as fast
import period_flow_physical as alt

def probe(y,m):
    p,q=y.transpose(2,0,1)
    c=(p.conj()**m*q).mean(1)
    d=p[:,0].conj()**m*q[:,-1]
    h=(abs(p[:,-1])**2+abs(q[:,-1])**2)
    return np.column_stack([np.ones(len(p)),np.tanh(c.real),np.tanh(c.imag),np.tanh(d.imag),
                          np.tanh(.20*h),np.sin((p[:,0].conj()*p[:,-1]).real)])

def one(m,seed,n,bench_rng):
    times=[]
    def run(stage,fn):
        start=time.perf_counter()
        z=fn()
        times.append(dict(m=m,seed=seed,n=n,stage=stage,ms=1000.*(time.perf_counter()-start)/n))
        return z
    d=run('draws',lambda:pc.draws(n,12,m,seed))
    t=np.tile(np.array([0.,.2,.5,.8]),n//4)*np.random.default_rng(seed+500).choice([-1.,1.],n)
    y=run('physical',lambda:pc.physical(d,m,theta=t)[0])
    v=run('velocity',lambda:ps.direction(ps.smooth(d,y),d,m))
    f=run('fields',lambda:pf.fields(d,m,t,v))
    options=[('simple',lambda:alt.basic(d,m,t,f,v)),('basic',lambda:fast.basic(d,m,t,f,v)),
             ('one',lambda:fast.components(d,m,t,f,v,steps=1)),
             ('four',lambda:fast.components(d,m,t,f,v,steps=4))]
    got={}
    for i in bench_rng.permutation(len(options)):
        name,fn=options[i];got[name]=run(name,fn)
    raw,z,clock,delta=got['four']
    err=max([abs(y-f.y).max(),abs(delta[:,0]-got['one'][3][:,0]).max()]+[
        abs(x-a).max() for j in ('simple','basic','one') for x,a in zip(got[j][:3],got['four'][:3])])
    if err>1.e-8:raise ArithmeticError(err)
    stats=dict(path=raw,clock=raw+clock,force=z,force_clock=z+clock)
    for j in range(delta.shape[1]):
        a=z+delta[:,j]
        stats['cg'+str(j+1)]=a
        stats['cg'+str(j+1)+'_clock']=a+clock
    h=1.e-5
    fd=(probe(pc.physical(d,m,theta=t+h)[0],m)-probe(pc.physical(d,m,theta=t-h)[0],m))/(2*h)
    return stats,probe(y,m),fd,t,times,err

def bench(reps=64):
    numba.set_num_threads(1)
    rng=np.random.default_rng(1455200000)
    one(3,1455200001,8,rng)
    hashes=lambda:{mod.__name__:hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
                   for mod in (pc,ps,pf,fast,alt)}
    initial=hashes()
    rows=[];raw=[];cost=[];err=0.
    for m in (1,2,3):
        bag=[]
        for j in range(reps):
            seed=1455200000+m*10000+j
            s,p,fd,t,times,e=one(m,seed,256,rng)
            raw.extend(times);bag.append((s,p,fd,t))
            err=max(err,e)
        stages={r['stage'] for r in raw}
        for name in sorted(stages):
            v=np.array([r['ms'] for r in raw if r['m']==m and r['stage']==name])
            cost.append(dict(m=m,stage=name,median_ms=np.median(v),lower=np.quantile(v,.25),
                             upper=np.quantile(v,.75)))
        stat={k:np.concatenate([d[0][k] for d in bag]) for k in bag[0][0]}
        p=np.concatenate([d[1] for d in bag]);fd=np.concatenate([d[2] for d in bag])
        t=np.concatenate([d[3] for d in bag])
        for a in (0.,.2,.5,.8):
            keep=abs(t)==a
            n=int(keep.sum())
            base=stat['force_clock'][keep]
            def se(q):return q.std(axis=0,ddof=1)/np.sqrt(n)
            for name,z in stat.items():
                x=z[keep]
                d=x-base
                residual=x[:,None]*p[keep]-fd[keep]
                diff=d[:,None]*p[keep]
                b=x*x;raw2=base*base
                ratio=b.sum()/raw2.sum()
                u=b-ratio*raw2
                rows.append(dict(m=m,theta=a,n=n,name=name,mean=x.mean(),mean_se=se(x),second=b.mean(),
                     second_se=se(b),ratio=ratio,ratio_se=se(u)/raw2.mean(),
                     max_share=b.max()/b.sum(),abs_max=abs(x).max(),
                     diff2=(d*d).mean(),diff2_se=se(d*d),paired=(b-raw2).mean(),paired_se=se(b-raw2),
                     max_probe_z=np.max(abs(residual.mean(0))/np.maximum(1.e-12,se(residual))),
                     max_diff_z=np.max(abs(diff.mean(0))/np.maximum(1.e-12,se(diff)))))
            print(m,a,[(r['name'],round(r['second'],3),round(r['ratio'],3),round(r['ratio_se'],3))
                    for r in rows if r['m']==m and r['theta']==a and r['name'] in
                    ('path','force','force_clock','cg1_clock','cg4_clock')],flush=True)
        save('period_global_flow_fast_dev',rows)
        save('period_global_flow_fast_times',raw)
        save('period_global_flow_fast_cost',cost)
    record('period_global_flow_fast_meta',dict(max_error=err,sources=initial,
          unchanged=initial==hashes(),numba=numba.__version__,threads=numba.get_num_threads()))
if __name__=='__main__':bench()
