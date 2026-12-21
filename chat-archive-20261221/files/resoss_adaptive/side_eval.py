"""Side-band observation experiment. Thresholding is separated from fitting and physical generation."""
from side_fit import *
import sensor_physics as sp
import scalar_eval as ev
import calibrated_test as cal
import paired_stats as ps
import sensor_network as sn
from scipy.stats import binomtest,binom,ttest_1samp
M=2048
B=8192
CHUNK=512
DIR=ROOT/'side_scores'
REFS=('llr','tangent','point','window','avg_side','force')
STATIC=('llr','fast','tangent','point','window','force','avg_side','side','dual','ideal')
COMP=('side','linear','simple','oracle','measure','micro')
def window_full(f,y,eps,p=5):
    # The upper-left block of the fully observed covariance is its marginal on the carrier increments.
    v,Y,alt=sb.expectations(y,f,eps,p,True)
    z=[]
    for shared in (False,True):
        D=sb.diffusion(f,eps,shared,f['speed'])
        C=sb.calculate(f,D,f['v'],eps,p,sb.R,True)
        O=f['rot']
        L=O@C[:,:,:4,:4]@sb.tr(O)
        A=O@C[:,:,4:8,4:8]@sb.tr(O)
        U=O@C[:,:,4:8,:4]@sb.tr(O)
        X=v[:,:-1,:4]+v[:,1:,4:8]
        X[...,0]+=alt if shared else Y
        G,d=sb.block(L[:,:-1]+A[:,1:],U[:,1:-1],X)
        z.append(sb.convert(G,d,eps))
    return np.stack(z,axis=1)
def bank(name):
    return sl.load_models(MODELS/f'{name}_linear.npz')['tangent'],{
        mode+'_'+str(j):q for j in range(REPS) for mode,q in restore(name,j)[0].items()}
def score_clipped(g,lam):
    h=np.clip(g[:,1,0]-g[:,0,0],-14.,14.)
    z=g.copy();z[:,0,0]=0.;z[:,1,0]=h
    return sb.score(z,lam)
def predictions(x,eps,lam,models):
    raw=x['raw']
    n=len(raw)
    def old(z):return ss.projected(ss.components(z,eps),eps,lam)[0]
    out=dict(llr=old(x['single']),fast=sn.fixed(sn.variables(x['single'],eps,lam)),
        tangent=sl.predict(raw,eps,lam,models[0]))
    parts=[]
    for i in range(0,n,CHUNK):
        y=raw[i:i+CHUNK]
        f=sb.fetch(y,eps)
        d=dict(point=score_clipped(sb.cells(f,eps,mode='point'),lam),
               window=score_clipped(sb.cells(f,eps),lam),
               force=score_clipped(window_full(f,y,eps),lam),
               avg_side=score_clipped(sb.grid(y,f,eps,p=5,physical=False),lam))
        q=suff(y,eps)
        d['side']=sb.score(reconstruct(q),lam)
        parts.append((d,q))
    out.update({k:np.concatenate([d[k] for d,q in parts])for k in parts[0][0]})
    out.update(dual=old(x['dual']),ideal=old(x['ideal']))
    assert tuple(out)==STATIC
    q=np.concatenate([q for d,q in parts])
    for key,z in models[1].items():out[key]=np_predict(q,z)
    return out
def evaluate(models,i,j):
    name,eps,lam,n=CFG[i]
    scores=[]
    for split in range(3):
        seed=960000000+10000000*i+j*10000+split*1000
        x=sp.draw(B,seed,eps,lam,'cpu',on=bool(split==2))
        y=predictions(x,eps,lam,models)
        if not split:keys=list(y)
        assert keys==list(y)
        v=np.column_stack(list(y.values()))
        assert np.isfinite(v).all()
        scores.append(v)
    auc=[ev.auc(x,y) for x,y in zip(scores[1].T,scores[2].T)]
    agg=np.stack([v.reshape(-1,n,len(keys)).sum(1) for v in scores])
    return dict(group=agg,auc=auc,keys=keys,example=np.stack([s[:128] for s in scores]),device='cpu')
def generate():
    torch.set_num_threads(1)
    assert all(dest(name,j).exists() for name,_,_,_ in CFG for j in range(REPS))
    DIR.mkdir(exist_ok=True)
    for i,(name,eps,lam,n) in enumerate(CFG):
        assert M*n%B==0
        models=bank(name)
        for j in range(M*n//B):
            f=DIR/f'{name}_{j:02d}.npz'
            if f.exists():
                with np.load(f,allow_pickle=False) as q:
                    assert q['group'].shape==(3,B//n,len(models[1])+len(STATIC))
                continue
            t=time.perf_counter()
            d=evaluate(models,i,j)
            np.savez_compressed(f,**d)
            print(name,j,round(time.perf_counter()-t,2),flush=True)
def read_case(name,n):
    stats=[];aucs=[]
    for j in range(M*n//B):
        with np.load(DIR/f'{name}_{j:02d}.npz',allow_pickle=False) as q:
            if not j:keys=list(q['keys'])
            assert keys==list(q['keys'])
            stats.append(q['group']);aucs.append(q['auc'])
    return keys,np.concatenate(stats,1),np.mean(aucs,axis=0)
def summary():
    out=[];means=[];frozen=[];paired=[]
    T=len(CFG)*(len(STATIC)+len(MODES)*REPS)
    ranks=cal.ranks(M,tasks=T)
    for name,eps,lam,n in CFG:
        keys,(ref,a,b),aucs=read_case(name,n)
        assert len(keys)*len(CFG)==T and ref.shape==a.shape==b.shape==(M,len(keys))
        for rule,k in ranks.items():
            threshold=np.sort(ref,axis=0)[-k]
            neg=a>threshold;pos=b>threshold
            # Conservative ties, fixed false alarm ordinal on the held-out negative data only for ROC reporting.
            q=np.sort(a,axis=0)[-103];fpr=(a>q).mean(0);roc=(b>q).mean(0)
            for i,key in enumerate(keys):
                p,l,h=cal.wilson(pos[:,i]);r,u,v=cal.wilson(neg[:,i])
                out.append(dict(case=name,n=n,key=key,rule=rule,k=k,threshold=threshold[i],power=p,lo1=l,hi1=h,
                                false_positive=r,lo0=u,hi0=v,auc=aucs[i],groups=M,roc_fpr=fpr[i],roc_power=roc[i]))
            for x,y in [('side',y) for y in REFS]+[('free_0','side')]:
                d=cal.difference(pos[:,keys.index(x)],pos[:,keys.index(y)])
                frozen.append(dict(case=name,n=n,key=x,other=y,rule=rule,**d,primary=int(rule=='marginal'),holm=''))
            S={'side':np.repeat(pos[:,keys.index('side')].mean(),REPS)}
            for mode in MODES:
                ix=[keys.index(f'{mode}_{j}')for j in range(REPS)]
                v=pos[:,ix].mean(0)
                S[mode]=v
                p,l,h=ci(v)
                means.append(dict(case=name,n=n,key=mode,rule=rule,k=k,mean=p,low=l,high=h,false_positive=neg[:,ix].mean(),
                    auc=aucs[ix].mean(),roc_power=roc[ix].mean(),reps=REPS))
            for y in COMP:
                d=S['free']-S[y]
                q,l,h=ci(d)
                p=ttest_1samp(d,0.).pvalue if d.std()>1.e-14 else float(abs(q)<1.e-14)
                win=int((d>0).sum());nz=int((d!=0).sum())
                paired.append(dict(case=name,key='free',other=y,rule=rule,delta=q,low=l,high=h,
                     wins=win,nz=nz,p=p,primary=int(rule=='marginal'),holm='',
                     sign=binomtest(win,nz,.5).pvalue if nz else 1.,holm_sign=''))
            print(name,rule,{k:round(float(v.mean()),4) for k,v in S.items()},flush=True)
    assert ps.adjust(frozen)==21 and ps.adjust(paired)==18
    aux=[dict(p=r['sign'],primary=r['primary'],holm='')for r in paired]
    assert ps.adjust(aux)==18
    for r,q in zip(paired,aux):r['holm_sign']=q['holm']
    save('side_results',out);save('side_frozen',frozen);save('side_avgs',means);save('side_sampling',paired)
    record('side_ranks',dict(tasks=T,groups=M,**ranks,failure_bound=T*binom.cdf(ranks['simultaneous']-1,M,.05)))
if __name__=='__main__':generate();summary()
