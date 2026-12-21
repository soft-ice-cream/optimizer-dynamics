"""Independent development comparison, controlling on the observation fibre."""
from common import np,time,save
import period_core as pc
import period_shift as ps
import period_flow_kernel as pf
import period_flow_fast as fast
import period_flow_fast_opt as op

def one(m,seed,n):
    d=pc.draws(n,12,m,seed)
    t=np.tile(np.array([0.,.2,.5,.8]),n//4)*np.random.default_rng(seed+500).choice([-1.,1.],n)
    y=pc.physical(d,m,theta=t)[0]
    v=ps.direction(ps.smooth(d,y),d,m)
    f=pf.fields(d,m,t,v)
    raw,direct,clk,cg=fast.components(d,m,t,f,v,steps=1)
    start=time.perf_counter()
    inc=op.correction(d,m,t,f,v,centers=1)
    cost=1000*(time.perf_counter()-start)/n
    base=direct+clk
    x=dict(path=raw,base=base,cg1=base+cg[:,0],empty=base+inc[:,0,1],newton=base+inc[:,1,1],
           no_clock_gradient=base+inc[:,1,0])
    return x,cost

def bench():
    one(3,1456000000,8)
    rows=[]
    for m in (1,2,3):
        pairs=[one(m,1456000000+m*10000+j,256) for j in range(64)]
        stats={k:np.concatenate([p[0][k] for p in pairs]) for k in pairs[0][0]}
        ms=np.median([p[1] for p in pairs])
        for j,t in enumerate((0.,.2,.5,.8)):
            b=stats['base'][j::4]
            for k,z in stats.items():
                x=z[j::4]
                w=x*x;d=x-b;n=len(x)
                ratio=w.sum()/(b@b)
                se=(w-ratio*b*b).std(ddof=1)/np.sqrt(n)/(b*b).mean()
                rows.append(dict(m=m,theta=t,name=k,n=n,second=w.mean(),ratio=ratio,ratio_se=se,
                        delta=d.mean(),delta_se=d.std(ddof=1)/np.sqrt(n),max_share=w.max()/w.sum(),
                        additional_ms=ms))
            print(m,t,[(r['name'],round(float(r['ratio']),4),round(float(r['ratio_se']),4))
                        for r in rows if r['m']==m and r['theta']==t and r['name'] in
                        ('empty','newton','cg1')],flush=True)
        save('period_global_flow_fast_opt_dev',rows)
if __name__=='__main__':bench()
