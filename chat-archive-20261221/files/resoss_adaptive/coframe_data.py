"""Make reproducible paired simulation data for moment regression."""
from coframe_harmonic import *
from period_store import dump,load
def group(z,t,d,seed,count=1,extra=False,anti=False):
    assert count==1 or count%2==0
    g,a=setup(z,t,d)
    D,side=addition(g,a,t,d)
    acc=dict(z=z,t=t,last=g['pos'][:,-1],side=side,**a)
    peaks=[];outs={}
    for i in range(count):
        e,c=draws(len(z),d,seed+i)
        r,q=labels(z,t,e,c,d,g,a,extra=extra and i==0,anti=anti and i==0)
        r['harm']=r['res']+side-sample(a,q,g,D,c,d)
        if anti and i==0:
            # A pair gets two simulator calls.
            h=q['anti']
            s=sample(a,h,g,D,-c,d)
            r['anti_harm']=r['anti_res']+side-.5*(sample(a,q,g,D,c,d)+s)
        peaks.append(q['peak'])
        for k,v in r.items():outs.setdefault(k,[]).append(v)
    for k,v in outs.items():
        if len(v)==1:
            acc[k]=v[0]
        else:
            acc[k]=np.mean(v,axis=0)
            acc['gap_'+k]=.5*(np.mean(v[::2],axis=0)-np.mean(v[1::2],axis=0))
    q=np.stack(peaks,1)
    acc['peak']=q.max(1);acc['sat']=(q>4.).mean(1)
    if not all(np.isfinite(q).all()for q in acc.values()):raise ArithmeticError('Invalid moments')
    return acc
def data(n,d,s,count=1,extra=False,anti=False,batch=1024):
    z,t=conditions(n,s)
    if count>64 or np.ceil(n/batch)>99:raise ValueError('overlapping seeds')
    rows=[]
    for k,i in enumerate(range(0,n,batch)):
        rows.append(group(z[i:i+batch],t[i:i+batch],d,s+1+100*k,count,extra,anti))
    return {k:np.concatenate([r[k]for r in rows])for k in rows[0]}
def file(m,i):
    return ROOT/'coframe_cache'/f'dev_{m}_{i}.npz'
def design(m,i):
    K,nu,heat,tau=[(12,1.,.5,.72),(4,1.,.5,.72),(12,.35,.5,.72),(12,1.,1.,.72),
                   (4,.35,1.,.72),(12,1.,.5,.96),(12,0.,.5,.72),(24,1.5,.5,.72),
                   (3,.25,.2,.72),(4,1.,.25,.48)][i]
    return Spec(m=m,K=K,nu=nu,heat=heat,tau=tau)
def init(m,i):return 3610000000+1000000*m+50000*i
def dev(m,start=0,end=8):
    tic=time.perf_counter()
    for i in range(start,end):
        if file(m,i).exists():continue
        d=design(m,i)
        s=init(m,i)
        a=data(8192,d,s,extra=True,anti=True)
        b=data(4096,d,s+15000,count=16,extra=True)
        dump(file(m,i),dict(train=a,test=b))
        print(m,i,d.K,d.heat,d.nu,round(time.perf_counter()-tic,1),flush=True)
if __name__=='__main__':dev(*map(int,sys.argv[1:]))
