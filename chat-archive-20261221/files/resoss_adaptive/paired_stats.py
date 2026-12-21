"""Group decisions at alpha=.05, treating train+test replication as independent unit."""
from common import *
from scipy.stats import ttest_1samp

def adjust(rows,field='primary'):
    seq=sorted([x for x in rows if x[field]],key=lambda x:x['p'])
    val=0.
    for i,r in enumerate(seq):
        val=max(val,min(1.,(len(seq)-i)*r['p']))
        r['holm']=val
    return len(seq)
def rate_stats(name,records,comparisons):
    """records[(setting,env,key)]=replicate by group array of ranks 1..100.
    comparisons(setting,env,keys) yields (model, reference, primary:bool)."""
    est=[];diff=[];parts=[];rates={}
    for (s,env,key),r in records.items():
        r=np.asarray(r)
        assert r.ndim==2 and len(r)>1 and r.min()>=1 and r.max()<=100
        v=(r<=5).mean(1)
        rates.setdefault((s,env),{})[key]=v
        p,l,h=ci(v)
        est.append(dict(case=s,env=env,key=key,reps=len(r),groups=r.size,rate=p,low=l,high=h))
        parts.extend(dict(case=s,env=env,key=key,rep=j,groups=r.shape[1],rate=q) for j,q in enumerate(v))
    for (s,env),d in rates.items():
        for key,ref,main in comparisons(s,env,list(d)):
            assert key!=ref
            v=d[key]-d[ref]
            p,l,h=ci(v)
            t=ttest_1samp(v,0.).pvalue if v.std()>1.e-14 else float(abs(p)<1.e-14)
            diff.append(dict(case=s,env=env,key=key,other=ref,reps=len(v),delta=p,low=l,high=h,
                  wins=(v>0).sum(),p=t,primary=int(main),holm=''))
    n=adjust(diff)
    save(name+'_stats',est);save(name+'_differences',diff);save(name+'_seeds',parts)
    return n
def write_data(name,records):
    np.savez_compressed(ROOT/(name+'_ranks.npz'),**{'__'.join(key):np.array(v,dtype='uint8') for key,v in records.items()})
def read_data(name):
    with np.load(ROOT/(name+'_ranks.npz'),allow_pickle=False) as obj:
        return {tuple(k.split('__')):v for k,v in obj.items()}
def choices(v,n,phase):
    """phase (g,100,n) contains complex *output* rotation, first row identity."""
    z=phase@v.reshape(-1,n,v.shape[-1])
    a=abs(z)
    return np.stack([(z.real>=z.real[:,0:1]).sum(1),(a>=a[:,0:1]).sum(1)],axis=1).astype('uint8')
