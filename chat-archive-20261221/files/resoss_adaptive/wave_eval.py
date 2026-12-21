"""Independent grouped evaluation of fixed raw-signal models."""
from wave_fit import *
import scalar_eval as ev
from scipy.stats import ttest_1samp
DIR=ROOT/'wave_scores'
M=2048
B=16384
COMPS=[('triple',k) for k in ('pair','shuffled','ind4','pair4','fisher','phys_triple')]+[
    ('gn_triple','gn_ind'),('gn_triple','gn_pair'),('scaled_triple','triple'),('scaled_triple','scaled_pair')]
def bank(name,dev):
    m={f'{key}_{j}':loadnet(name,j,key,dev)[0] for key in METHODS for j in range(REPS)}
    if name!='full':
        m.update({f'transfer_{j}':loadnet('full',j,'triple',dev)[0] for j in range(REPS)})
    return m
def evaluate(models,i,j,dev):
    name,eps,lam,n=CFG[i]
    scores=[]
    for split in range(3):
        seed=880000000+5000000*i+10000*j+split*1000
        x=sp.draw(B,seed,eps,lam,dev,on=bool(split==2))
        ref=ss.projected(ss.components(x['single'],eps),eps,lam)[0]
        out=[]
        with torch.inference_mode():
            a=torch.as_tensor(x['raw'].reshape(-1,1,192)/STD,device=dev,dtype=torch.float32)
            for key,z in models.items():
                y=torch.cat([z(b) for b in a.split(2048)])
                if j==split==0 and key.endswith('_0'):
                    check=z(a[:128])
                    assert torch.max(torch.abs(y[:128]-check)/(1.+y[:128].abs())).item()<3.e-4
                out.append(y)
                if len(out)%32==0:cadence(dev)
            v=torch.stack(out,1).cpu().numpy().astype(float)
        assert np.isfinite(v).all() and np.isfinite(ref).all()
        scores.append(np.column_stack([ref,v]))
    keys=['llr',*models.keys()]
    auc=[ev.auc(x,y) for x,y in zip(scores[1].T,scores[2].T)]
    agg=np.stack([s.reshape(-1,n,len(keys)).sum(1) for s in scores])
    return dict(group=agg,auc=auc,keys=keys,device=dev)
def generate():
    dev=wave_device();DIR.mkdir(exist_ok=True)
    for i,(name,eps,lam,n) in enumerate(CFG):
        assert n*M%B==0
        models=bank(name,dev)
        for j in range(n*M//B):
            f=DIR/f'{name}_{j:02d}.npz'
            if f.exists():
                with np.load(f,allow_pickle=False) as q:
                    assert q['group'].shape==(3,B//n,len(models)+1) and str(q['device'])==dev
                continue
            t=time.perf_counter()
            stats=evaluate(models,i,j,dev)
            np.savez_compressed(f,**stats)
            print(name,j,round(time.perf_counter()-t,2),flush=True)
def read_case(name,n):
    stats=[];aucs=[]
    for j in range(M*n//B):
        with np.load(DIR/f'{name}_{j:02d}.npz',allow_pickle=False) as q:
            if not j:keys=list(q['keys'])
            assert keys==list(q['keys'])
            stats.append(q['group']);aucs.append(q['auc'])
    return keys,np.concatenate(stats,1),np.mean(aucs,axis=0)
def summary(reader=read_case,prefix='wave'):
    out=[];means=[];paired=[]
    for name,eps,lam,n in CFG:
        keys,(cal,a,b),aucs=reader(name,n)
        k=int(.05*(M+1))
        assert k==102 and len(cal)==len(a)==len(b)==M
        threshold=np.sort(cal,axis=0)[-k]
        neg=a>threshold;pos=b>threshold
        for i,key in enumerate(keys):
            p,l,h=ev.cal.wilson(pos[:,i]);r,q,s=ev.cal.wilson(neg[:,i])
            out.append(dict(case=name,n=n,key=key,threshold=threshold[i],k=k,power=p,lo1=l,hi1=h,
                            false_positive=r,lo0=q,hi0=s,auc=aucs[i],groups=M))
        D={}
        for method in METHODS+(('transfer',) if name!='full' else ()):
            idx=[keys.index(f'{method}_{j}') for j in range(REPS)]
            d=pos[:,idx].mean(0);D[method]=d
            p,l,h=ci(d)
            means.append(dict(case=name,n=n,method=method,mean=p,low=l,high=h,
                              false_positive=neg[:,idx].mean(),auc=aucs[idx].mean(),reps=REPS))
        print(name,{k:round(float(u.mean()),3) for k,u in D.items()},flush=True)
        for x,y in COMPS:
            d=D[x]-D[y]
            m,l,h=ci(d)
            p=ttest_1samp(d,0.).pvalue if d.std()>1.e-14 else float(abs(m)<1.e-14)
            paired.append(dict(case=name,key=x,other=y,delta=m,low=l,high=h,p=p,wins=(d>0).sum(),primary=1,holm=''))
    assert ev.ps.adjust(paired)==30
    save(prefix+'_stats',out);save(prefix+'_avgs',means);save(prefix+'_differences',paired)
if __name__=='__main__':generate();summary()
