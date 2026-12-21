"""Fit the local predictors and learn mixture weights on disjoint trials."""
from pathlib import Path
import itertools, json, csv
from source import ROOT, WINDOW, START, COUNT, INDEX, load
from threadpoolctl import threadpool_limits
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
N,H=4096,256
SPLITS=dict(train=[1,9,10,11,13],cal=[2,5,8,12,14],test=[3,4,6,7,15,16,17])
CANDIDATES=[(1,0),(16,.001),(64,.001),(64,.00001),(256,.001),(256,.00001),(512,.001),(512,.01)]
BASE=2
D=len(CANDIDATES)
UNIT=np.eye(D)[BASE]
assert sorted(sum(SPLITS.values(),[]))==list(INDEX)

def fit(a,c):
    """Inputs contain only observed history, before the missing samples."""
    if len(a)!=N or len(c)!=N:raise ValueError('Expected two histories of length 4096')
    kernels=[]
    for p,group in itertools.groupby(CANDIDATES,key=lambda z:z[0]):
        x=np.ascontiguousarray(sliding_window_view(a,p))
        gram=x.T@x
        rhs=x.T@c[p-1:]
        mag=np.trace(gram)/p
        for _,ridge in group:
            kernels.append(np.linalg.solve(gram+ridge*mag*np.eye(p),rhs))
    corr=np.corrcoef(a,c)[0,1]
    if not np.isfinite(corr):raise ValueError('Invalid correlation')
    return kernels,float(corr)

def apply(a,kernels):
    if not N<len(a)<=N+H:raise ValueError('Supply 1 to 256 auxiliary samples after the history')
    return np.stack([np.ascontiguousarray(sliding_window_view(a[N-len(k)+1:],len(k)))@k for k in kernels])

def solve(S):
    """Global simplex optimum by active faces of the small positive definite QP."""
    V=S+1.e-6*np.eye(D)
    best=np.inf
    for size in range(1,D+1):
        for sub in itertools.combinations(range(D),size):
            I=list(sub)
            w=np.zeros(D)
            v=np.linalg.solve(V[np.ix_(I,I)],np.ones(size))
            if v.min()<0:continue
            w[I]=v/v.sum()
            objective=w@V@w
            if objective<best:best=objective;opt=w.copy()
    grad=V@opt
    assert np.min(grad-opt@grad)>-1.e-7
    return opt

def fit_weights(train_S,train_class):
    """Training uses response errors. Test-time class labels use visible histories only."""
    pooled=solve(train_S.mean(0))
    pooled=np.tile(pooled,(2,1))
    by_class=[];singles=[]
    for j in range(2):
        mask=train_class==j
        avg=(train_S[mask] if mask.any() else train_S).mean(0)
        by_class.append(solve(avg))
        singles.append(np.eye(D)[np.argmin(np.diag(avg))])
    return dict(mixture=np.array(by_class),pooled=pooled,best_single=np.array(singles),
                fir256=np.tile(np.eye(D)[4],(2,1)),fir512=np.tile(np.eye(D)[6],(2,1)),
                uniform=np.full((2,D),1./D))

def predict(aux,history,weights,scale):
    """Estimate C on the supplied prefix of the gap using only observed data."""
    kernels,corr=fit(aux[:N],history)
    out=apply(aux,kernels)
    w=np.asarray(weights)[int(abs(corr)>=.95)]
    if not (0<=scale<=1 and np.isclose(np.sum(w),1.) and np.min(w)>=0):
        raise ValueError('Invalid scale or weights')
    return (UNIT+scale*(w-UNIT))@out

def measure():
    raw=load()
    maxdiff=0.
    values=[]
    for t,(A,C) in raw.items():
        for i,(a,c) in enumerate(zip(A,C)):
            end=START+WINDOW*i+N
            k,corr=fit(a[:N],c[:N])
            estimates=apply(a,k)
            for h in (1,32,128):
                pred=apply(a[:N+h],k)
                maxdiff=max(maxdiff,float(np.max(np.abs(estimates[:,:h]-pred))))
            # Evaluation labels enter only after the candidate predictions are fixed.
            y=c[N:]
            scale=np.mean(c[:N]**2)
            assert scale>0
            e=estimates-y[None,:]
            gram=e@e.T/(H*scale)
            assert np.isfinite(gram).all()
            values.append(dict(trial=t,end=end,corr=corr,energy=scale,target=np.mean(y*y),S=gram))
    assert maxdiff<1.e-8
    scores={k:np.array([r[k] for r in values]) for k in values[0]}
    np.savez_compressed(ROOT/'statistics.npz',**scores,maxdiff=maxdiff)

def write(name,rows):
    with (ROOT/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def cap(S,w):
    # S is the normalized error Gram of causal predictors.  e_b=b-y.
    d=w-UNIT
    A=np.einsum('bi,bij,bj->b',d,S,d)
    B=-np.einsum('bi,bi->b',d,S[:,:,BASE])
    assert A.min()>=-1.e-8
    g=np.ones(len(A))
    ix=A>1.e-15
    g[ix]=np.clip((np.sqrt(B[ix]**2+.02*A[ix])+B[ix])/A[ix],0.,1.)
    assert np.max(A*g*g-2*B*g)<=.02000001
    return g

def rank_limit(g):
    k=(len(g)+1)//20
    return float(np.sort(g)[k-1]) if k else 0.

def generate():
    with np.load(ROOT/'statistics.npz') as f:
        S=f['S'];trial=f['trial'];corr=f['corr'];energy=f['energy'];target=f['target']
        offset=f['end'];maxdiff=float(f['maxdiff'])
    train,cal,test=[np.isin(trial,seq) for seq in SPLITS.values()]
    cls=(abs(corr)>=.95).astype(int)
    weights=fit_weights(S[train],cls[train])
    base=S[:,BASE,BASE]
    output=[];settings={};tables=[];details=[]
    meta=json.loads((ROOT/'ranges.json').read_text())
    states=np.array([meta[str(t)]['info']['state'] for t in trial])
    groups={'all':test}
    groups.update({name:test&(states==name) for name in np.unique(states[test])})
    groups.update({f't{t}':trial==t for t in SPLITS['test']})
    for model,params in weights.items():
        limits=cap(S[cal],params[cls[cal]])
        trial_caps=[np.min(limits[trial[cal]==t]) for t in SPLITS['cal']]
        scales=dict(full=1.,window=rank_limit(limits),trial=rank_limit(trial_caps))
        settings[model]=dict(weights=params.tolist(),scales=scales)
        for i,c in zip(np.where(cal)[0],limits):
            details.append(dict(method=model,trial=trial[i],offset=offset[i],cap=c))
        for policy,g in scales.items():
            w=UNIT+g*(params[cls]-UNIT)
            mse=np.einsum('bi,bij,bj->b',w,S,w)
            diff=mse-base
            harm=diff>.02+1.e-10
            def legacy(loss,mask):
                return np.mean([(loss[trial==t]@energy[trial==t])/target[trial==t].sum() for t in np.unique(trial[mask])])
            for idx in np.where(test)[0]:
                output.append(dict(method=model,policy=policy,scale=g,trial=trial[idx],offset=offset[idx],
                                  state=states[idx],class_id=cls[idx],corr=corr[idx],base=base[idx],loss=mse[idx],
                                  excess=diff[idx],harm=int(harm[idx]),energy=energy[idx],target=target[idx]))
            for name,ix in groups.items():
                leave=[100*(1-mse[ix&(trial!=t)].mean()/base[ix&(trial!=t)].mean()) for t in np.unique(trial[ix])] if len(np.unique(trial[ix]))>1 else [np.nan]
                comp=legacy(base,ix); est=legacy(mse,ix)
                row=dict(method=model,policy=policy,group=name,n=int(ix.sum()),scale=g,base=base[ix].mean(),
                         loss=mse[ix].mean(),gain=100*(1-mse[ix].mean()/base[ix].mean()),harm=harm[ix].mean(),
                         n_harm=int(harm[ix].sum()),worse=(diff[ix]>1e-10).mean(),max_extra=diff[ix].max(),
                         leave_low=min(leave),leave_high=max(leave),legacy_base=comp,legacy=est,legacy_gain=100*(1-est/comp))
                tables.append(row)
                if name=='all' and policy!='trial':print(model,policy,*[round(float(row[k]),5) for k in ['scale','base','loss','gain','harm','leave_low','leave_high','legacy_gain']])
    write('windows',output)
    write('caps',details)
    write('summary',tables)
    (ROOT/'settings.json').write_text(json.dumps(dict(splits=SPLITS,candidates=CANDIDATES,methods=settings,
                  max_prefix_change=maxdiff,counts={k:np.bincount(cls[np.isin(trial,t)],minlength=2).tolist() for k,t in SPLITS.items()}),indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        measure()
        generate()
