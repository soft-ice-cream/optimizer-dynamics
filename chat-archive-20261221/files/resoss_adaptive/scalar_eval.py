"""End-to-end held-out evaluation. All models are frozen before this process starts."""
from scalar_fit import *
import calibrated_test as cal
import paired_stats as ps
from scipy.stats import binom,ttest_1samp
import sensor_physics as sp
from concurrent.futures import ThreadPoolExecutor
M=4096
BATCH=16384
REFS=('fixed','llr','wave_triple_0','angular')
DATA=ROOT/'scalar_scores'
def freeze(name,dev):
    models={}
    for j in range(REPS):
        for law in LAWS:
            fit,_=restore(path(name,j,law),dev)
            for k,(z,m,s) in fit.items():
                models[f'{k}_{law}_{j}']=(k,z,torch.as_tensor(m,device=dev),torch.as_tensor(s,device=dev))
    return models
def analytic(x,eps,lam):
    v=ss.stats(x['single'],eps,lam)[0]
    for key in ('dual','ideal'):
        a=ss.components(x[key],eps)
        v['llr_'+key]=ss.projected(a,eps,lam)[0]
        v['angular_'+key]=ss.project_cells(ss.reduce_cells(a,'split'),eps,lam).real
    return v
def inference(x,eps,lam,bank,dev,verify=False):
    f=inputs(x['raw'],eps,lam)
    q={key:torch.as_tensor(np.ascontiguousarray(v),device=dev) for key,v in f.items()}
    out={}
    with torch.inference_mode():
        for key,(k,z,m,s) in bank.items():
            a=((q[k]-m)/s).float()
            out[key]=torch.cat([z(b) for b in a.split(2048)],0)
        v=torch.stack(list(out.values()),1).cpu().numpy().astype(float)
    if verify:
        for j,key in enumerate(out):
            if not key.endswith('_independent_0'):continue
            k,z,m,s=bank[key]
            y=predict(f[k],(z,m.cpu().numpy(),s.cpu().numpy()))
            assert abs(y-v[:,j]).max()<2.e-5
    return dict(fixed=fixed(f['ratio']),**dict(zip(out,v.T)))
def auc(x,y):
    """Within-block empirical AUROC, all positive-negative pairs with half credit for ties."""
    u=np.sort(x)
    return float(np.mean(u.searchsorted(y,side='left')+u.searchsorted(y,side='right'))/(2.*len(x)))
def evaluate(i,j,bank,dev,pool):
    name,eps,lam,n=CFG[i]
    seed0=810000000+i*10000000+j*10000
    scores=[]
    for split in (0,1,2):
        s=seed0+1000*split
        x=sp.draw(BATCH,s,eps,lam,dev,on=bool(split==2))
        job=pool.submit(analytic,x,eps,lam)
        pred=inference(x,eps,lam,bank,dev,j==0 and split==0)
        d=job.result();d.update(pred)
        if split==0:keys=list(d)
        assert keys==list(d)
        v=np.column_stack(list(d.values()))
        assert np.isfinite(v).all()
        scores.append(v)
    a=[auc(x,y) for x,y in zip(scores[1].T,scores[2].T)]
    agg=np.stack([z.reshape(-1,n,len(keys)).sum(1) for z in scores])
    return dict(keys=keys,group=agg,auc=a,example=np.stack([z[:128] for z in scores]),device=dev)
def generate():
    dev=configure()
    for name,eps,lam,n in CFG:
        for j in range(REPS):
            for k in LAWS:assert path(name,j,k).exists()
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i,(name,eps,lam,n) in enumerate(CFG):
            assert M*n%BATCH==0
            bank=freeze(name,dev)
            for j in range(M*n//BATCH):
                file=DATA/f'{name}_{j:02d}.npz'
                if file.exists():
                    with np.load(file,allow_pickle=False) as z:
                        assert str(z['device'])==dev and z['group'].shape==(3,BATCH//n,83)
                    continue
                t=time.perf_counter()
                d=evaluate(i,j,bank,dev,pool)
                assert len(d['keys'])==83
                np.savez_compressed(file,**d)
                print(name,j,round(time.perf_counter()-t,2),flush=True)
def read_case(name,n):
    scores=[];curves=[]
    for j in range(M*n//BATCH):
        with np.load(DATA/f'{name}_{j:02d}.npz',allow_pickle=False) as d:
            if not j:keys=list(d['keys'])
            assert keys==list(d['keys'])
            scores.append(d['group']);curves.append(d['auc'])
    V=np.concatenate(scores,axis=1)
    assert V.shape==(3,M,len(keys))
    return keys,V,np.mean(curves,axis=0)
def summary():
    stats=[];frozen=[];paired=[];avg=[]
    r=cal.ranks(tasks=3*83)
    for name,eps,lam,n in CFG:
        keys,(ref,u,v),val=read_case(name,n)
        for rule,k in r.items():
            threshold=np.sort(ref,axis=0)[-k]
            neg=u>threshold;pos=v>threshold
            for i,key in enumerate(keys):
                f,a,b=cal.wilson(neg[:,i]);p,l,h=cal.wilson(pos[:,i])
                stats.append(dict(case=name,n=n,key=key,rule=rule,k=k,threshold=threshold[i],false_positive=f,
                    lo0=a,hi0=b,power=p,lo1=l,hi1=h,auc=val[i],groups=M))
            for key in REFS:
                a=keys.index('ratio_triple_0');b=keys.index(key)
                q=cal.difference(pos[:,a],pos[:,b])
                frozen.append(dict(case=name,n=n,rule=rule,model='ratio_triple_0',other=key,
                    **q,primary=int(rule=='marginal'),holm=''))
            for kind in INPUTS:
                D={}
                for law in LAWS:
                    idx=[keys.index(f'{kind}_{law}_{j}') for j in range(REPS)]
                    power=pos[:,idx].mean(0)
                    D[law]=power
                    p,l,h=ci(power)
                    avg.append(dict(case=name,n=n,rule=rule,kind=kind,law=law,mean=p,low=l,high=h,
                        false_positive=neg[:,idx].mean(),auc=val[idx].mean(),reps=REPS))
                for law in ('independent','pair'):
                    d=D['triple']-D[law]
                    p,l,h=ci(d)
                    value=ttest_1samp(d,0.).pvalue if d.std()>1.e-14 else float(abs(p)<1.e-14)
                    paired.append(dict(case=name,n=n,rule=rule,kind=kind,key='triple',other=law,
                        delta=p,low=l,high=h,wins=(d>0).sum(),p=value,primary=int(rule=='marginal' and kind!='ratio'),holm=''))
    assert ps.adjust(frozen)==ps.adjust(paired)==12
    save('scalar_results',stats);save('scalar_frozen',frozen);save('scalar_sampling',paired);save('scalar_avgs',avg)
    record('scalar_ranks',dict(**r,tasks=249,alpha=.05,cal=M,fail=249*binom.cdf(r['simultaneous']-1,M,.05)))
    for row in avg:
        if row['rule']=='marginal':print(row['case'],row['kind'],row['law'],round(float(row['mean']),3))
if __name__=='__main__':generate();summary()
