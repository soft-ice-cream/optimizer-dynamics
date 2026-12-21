"""Test-power comparison with matched independent null calibration and conditional guarantees."""
from gain import *
from orbit_test import SETTINGS
import paired_stats as ps
from scipy.stats import binom,binomtest
GROUPS=4096
METHODS=('raw','clean','broad','matched','raw_adapt','adapt','adapt_ridge')
REF=('raw_adapt','clean','matched')
BATCH=32768
def ranks(n=GROUPS,alpha=.05,delta=.05,tasks=21):
    k=int(np.floor(alpha*(n+1)))
    safe=int(binom.ppf(delta/tasks,n,alpha))
    assert binom.cdf(safe-1,n,alpha)<=delta/tasks<binom.cdf(safe,n,alpha)
    return {'marginal':k,'simultaneous':safe}
def summarize(v,n):
    y=v.reshape(-1,n)
    return np.sqrt(2.)*y.real.sum(1)/np.sqrt((abs(y)**2).sum(1))
def predict(x,n,models):
    tr,raw=models
    hf=representation(x,kind='slim')
    out={k:forward(hf,tr[1][k],tr[0]) for k in ('clean','broad','matched')}
    out['raw']=forward(hf,raw[1]['clean'],raw[0])
    a=estimate(x,n,tr[3])
    z,_=integrate(x,a,tr)
    out['adapt']=z[''];out['adapt_ridge']=z['_ridge']
    b=estimate(x,n,raw[3])
    y,_=integrate(x,b,raw)
    out['raw_adapt']=y['']
    return np.column_stack([summarize(out[k],n) for k in METHODS])
def generate():
    import physical_gpu as phys
    device='cuda' if phys.torch.cuda.is_available() else 'cpu'
    phys.verify(device)
    dst=ROOT/'calibration';dst.mkdir(exist_ok=True)
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        seed=460000000+1000000*i
        models=[train(seed,eps,lam,law) for law in ('orbit5','raw')]
        for split in range(3):
            path=dst/f'{name}_{split}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as z:
                    assert list(z['methods'])==list(METHODS) and z['score'].shape==(GROUPS,7)
                    assert str(z['device'])==device
                continue
            seed0=470000000+10000000*i+1000000*split
            rows=[];start=time.perf_counter()
            assert GROUPS*n%BATCH==0
            for j in range(GROUPS*n//BATCH):
                s=seed0+1000*j
                x=phys.simulate(BATCH,s,eps,split==2,lam,device)
                sign=np.random.default_rng(s+10).choice([-1.,1.],len(x))
                rows.append(predict(distort(x,.35*sign),n,models))
                if (j+1)%16==0:print(name,split,j+1,round(time.perf_counter()-start,1),flush=True)
            a=np.concatenate(rows)
            assert a.shape==(GROUPS,len(METHODS)) and np.isfinite(a).all()
            np.savez_compressed(path,score=a,methods=METHODS,device=device,seconds=time.perf_counter()-start)
            print(name,split,round(time.perf_counter()-start,2),np.round(a.mean(0),3),flush=True)
def wilson(x):
    z=1.959963984540054
    n=len(x);p=x.mean()
    center=(p+.5*z**2/n)/(1+z**2/n)
    r=z*np.sqrt(p*(1-p)/n+.25*(z/n)**2)/(1+z**2/n)
    return p,center-r,center+r
def difference(u,v):
    d=u.astype(float)-v.astype(float)
    a=int((d>0).sum());b=int((d<0).sum())
    p=binomtest(a,a+b,.5).pvalue if a+b else 1.
    val,lo,hi=ci(d)
    return dict(delta=val,low=lo,high=hi,n10=a,n01=b,p=p)
def read_case(name):
    rows=[]
    for split in range(3):
        with np.load(ROOT/'calibration'/f'{name}_{split}.npz',allow_pickle=False) as obj:
            assert list(obj['methods'])==list(METHODS)
            rows.append(obj['score'])
    return rows
def summary():
    stats=[];diff=[]
    r=ranks()
    for name,eps,lam,n in SETTINGS:
        cal,neg,pos=read_case(name)
        assert cal.shape==neg.shape==pos.shape==(GROUPS,len(METHODS))
        for test,k in r.items():
            threshold=np.sort(cal,axis=0)[-k]
            d0=neg>threshold;d1=pos>threshold
            for j,key in enumerate(METHODS):
                a,b,c=wilson(d0[:,j]);p,l,h=wilson(d1[:,j])
                stats.append(dict(case=name,n=n,rule=test,key=key,k=k,threshold=threshold[j],
                    false_positive=a,lo0=b,hi0=c,power=p,lo1=l,hi1=h,groups=GROUPS))
                if key!='adapt':
                    v=difference(d1[:,METHODS.index('adapt')],d1[:,j])
                    diff.append(dict(case=name,n=n,rule=test,key='adapt',other=key,**v,primary=int(key in REF),holm=''))
        print(name,[(v['rule'],round(float(v['false_positive']),4),round(float(v['power']),4)) for v in stats if v['case']==name and v['key']=='adapt'])
    assert ps.adjust(diff)==18
    save('calibration_stats',stats);save('calibration_differences',diff)
    record('calibration_ranks',dict(**r,cal_size=GROUPS,alpha=.05,tasks=21,simultaneous_failure_bound=21*binom.cdf(r['simultaneous']-1,GROUPS,.05)))
if __name__=='__main__':generate();summary()
