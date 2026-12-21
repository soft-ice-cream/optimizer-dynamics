"""Paired development diagnostics only, comparing unbiased second labels.

For a common exact shift, Delta is the same before and after translation.
Use the identity E(Delta*u)=0 before estimating excess population variance.
Measured costs include generating random inputs and the training Y. The
frozen fast API computes Y internally and does not expose it, so retaining
an external copy is charged. Times sum separately measured primitives per
batch. Paths and hybrid use the full multi-label simulator as released.
"""
from common import np,time,record,save
import hashlib,platform,sys,numba
from pathlib import Path
import period_core as pc
import period_global as pg
import period_global_second as ps
import period_shift as shift
import period_global_shift as gs
import period_exact as boundary
import period_fast_rb as rb
import period_fast_rb_plus as plus

BUILD={
    'path':['core'],'hybrid':['core'],'hybrid_control':['core','global1'],
    'boundary':['boundary'],'boundary_control':['boundary','global1'],
    'fast_one':['wave','fast'],'fast':['wave','fast'],
    'plus':['wave','plus'],'exact':['wave','exact']
}

def one(n,m,K,seed,rng):
    rows=[]
    def timed(name,fn):
        t=time.perf_counter();c=time.process_time()
        result=fn()
        cpu=time.process_time()-c;wall=time.perf_counter()-t
        rows.append(dict(m=m,K=K,seed=seed,n=n,stage=name,
                         ms=wall*1000./n,ms_cpu=cpu*1000./n))
        return result
    d=timed('draws',lambda:pc.draws(n,K,m,seed))
    y=timed('wave',lambda:pc.physical(d,m,theta=0.)[0])
    def bdl():
        y0,b=boundary.stats(d,m)
        return y0,boundary.from_steps(b)
    options=[
        ('global1',lambda:pg.from_observations(d,m,y)),
        ('exact',lambda:ps.from_observations(d,m,y)),
        ('core',lambda:pc.physical(d,m)),
        ('boundary',bdl),
        ('fast',lambda:rb.details(d,m)),
        ('plus',lambda:plus.details(d,m)),
        ('shift',lambda:shift.global_parts(d,m,y,z=shift.smooth(d,y)))]
    out={}
    for idx in rng.permutation(len(options)):
        name,fn=options[idx]
        out[name]=timed(name,fn)
    exact=out['exact'];e,u=exact.T
    lab=timed('combine',lambda:shift.combine(exact,*out['shift']))
    b=out['boundary'][1];q=out['core'][1]
    a=out['fast'];p=out['plus'];g=out['global1']
    err=max(abs(y-out['core'][0]).max(),abs(y-out['boundary'][0]).max(),
            abs(e-g).max(),abs(a[:,0]-e).max(),abs(p[:,0]-e).max(),
            abs(a[:,2]-p[:,2]).max(),abs(a[:,8]-q[:,0,0]).max(),
            abs(q[:,5,0]-b[:,0]).max())
    if err>1.e-7 or min(u-a[:,2]) < -1.e-7:raise ArithmeticError(err)
    data=dict(path=q[:,0,1],hybrid=q[:,5,1],
              hybrid_control=q[:,5,1]-2.*g*(q[:,5,0]-g),
              boundary=b[:,1],boundary_control=b[:,1]-2.*g*(b[:,0]-g),
              fast_one=a[:,2]+a[:,3]**2,fast=a[:,1],plus=p[:,1],exact=u,
              base=a[:,2],shifted=lab[:,1],e=e,shifted_e=lab[:,0])
    return rows,data,err

def stats(m,K,collect,spend):
    rows=[];times=[];time_map={}
    x={k:np.concatenate([h[k] for h in collect]) for k in collect[0]}
    n=len(x['exact'])
    times_in_blocks=[{r['stage']:r['ms'] for r in z} for z in spend]
    for k in times_in_blocks[0]:
        val=np.array([z[k] for z in times_in_blocks])
        times.append(dict(m=m,K=K,n=n,stage=k,q25_ms=np.quantile(val,.25),
                          median_ms=np.median(val),q75_ms=np.quantile(val,.75)))
    def cost(name,moved):
        stages=['draws']+BUILD[name]
        if moved:stages+=['shift','combine']
        return np.array([sum(z[k] for k in stages) for z in times_in_blocks])
    def se(y):return y.std(ddof=1)/np.sqrt(len(y))
    def z(y):return y.mean()/se(y) if y.std()>0. else 0.
    for moved in (0,1):
        u=x['shifted'] if moved else x['exact']
        num=u*u
        for name in BUILD:
            d=x[name]-x['exact']
            ds=d*d
            excess=ds.sum()/num.sum()
            qe=se(ds-excess*num)/num.mean()
            t=cost(name,moved);tr=cost('exact',moved)
            ratio=np.median(t/tr)
            outer=ds.reshape(len(spend),-1).sum(axis=1)
            inner=num.reshape(len(spend),-1).sum(axis=1)
            omit=(ds.sum()-outer)/(num.sum()-inner)
            raw=(u+d)**2
            row=dict(m=m,K=K,n=n,shift=moved,name=name,
                     exact2=num.mean(),exact2_se=se(num),extra2=ds.mean(),extra2_se=se(ds),
                     diff=d.mean(),diff_se=se(d),diff_z=z(d),orth_z=z(d*u),
                     ratio=1.+excess,se=qe,ratio_raw=raw.sum()/num.sum(),
                     ratio_droplo=1.+omit.min(),ratio_drophi=1.+omit.max(),
                     max_share_truth=num.max()/num.sum(),
                     max_share_error=ds.max()/ds.sum() if ds.sum()>0. else 0.,
                     ms=np.median(t),ms_lo=np.quantile(t,.25),ms_hi=np.quantile(t,.75),
                     time_ratio=ratio,cost_variance_ratio=ratio*(1.+excess))
            rows.append(row)
    d=x['base']-x['exact']
    bias=dict(m=m,K=K,n=n,mean_bias=d.mean(),se=se(d),max_bias=d.max(),
              median_omitted_term=-np.median(d),E_squared_omitted=(d@d)/len(d),
              extra_var_ratio_plus=np.mean((x['plus']-x['exact'])**2)/np.mean((x['fast']-x['exact'])**2),
              extra_var_ratio_reflect=np.mean((x['fast']-x['exact'])**2)/np.mean((x['fast_one']-x['exact'])**2),
              first_var_ratio_shift=np.sum(x['shifted_e']**2)/np.sum(x['e']**2),
              second_var_ratio_shift=np.sum(x['shifted']**2)/np.sum(x['exact']**2))
    return rows,times,bias

def bench():
    numba.set_num_threads(1)
    def hashes():
        return {mod.__name__:hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
                for mod in (pc,pg,ps,shift,gs,boundary,rb,plus)}
    start=hashes()
    rng=np.random.default_rng(1453000000)
    one(8,3,12,1453000001,rng)
    raw=[];rows=[];times=[];bias=[];error=0.
    for K,reps in ((12,64),(48,12)):
        for m in (1,2,3):
            collect=[];spend=[]
            for j in range(reps):
                seed=1453000000+100000*m+100*K+j
                r,x,e=one(256,m,K,seed,rng)
                raw.extend(r);collect.append(x);spend.append(r);error=max(error,e)
            summary,t,b=stats(m,K,collect,spend)
            print(K,m,[(a['name'],round(a['ratio'],6),round(a['se'],5),
                         round(a['ms'],4),round(a['cost_variance_ratio'],3))
                       for a in summary if a['name'] in ('exact','fast','hybrid_control','plus')],flush=True)
            rows.extend(summary);times.extend(t);bias.append(b)
            save('period_global_fast_bench',rows)
            save('period_global_fast_times',times)
            save('period_global_fast_rawtimes',raw)
            save('period_global_fast_bias',bias)
    record('period_global_fast_meta',dict(python=sys.version,numpy=np.__version__,
           numba=numba.__version__,threads=numba.get_num_threads(),
           platform=platform.platform(),processor=platform.processor(),
           max_check=error,sources=start,unchanged=(hashes()==start)))
if __name__=='__main__':bench()
