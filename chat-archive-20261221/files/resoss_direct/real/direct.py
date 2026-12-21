"""Trial-held-out, directly constrained training of a two-unit hard threshold network."""
from pathlib import Path
import itertools, csv, json
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
TRIALS=tuple(range(1,18))
OLD=([1,9,10,11,13],[2,5,8,12,14],[3,4,6,7,15,16,17])
I=np.eye(8)
BASE=I[2]
FIXED=dict(fir64=BASE,fir256=I[4],fir512=I[6],uniform=I.mean(0))
NETS=dict(free=(False,False,.25),frequency=(True,False,.25),severity=(False,True,.25),
          no_reward=(True,True,0.),direct=(True,True,.25))
METHODS=list(FIXED)+['half_gate','legacy']+list(NETS)
THRESH=(np.arange(10,96,5)/100,np.array([.95,.96,.97,.98,.99,.995,.999]))
verts=I[np.arange(8)!=2]
DICTIONARY=np.vstack([verts,[(a+b)*.5 for a,b in itertools.combinations(verts,2)],I.mean(0)])
STEPS=np.arange(1,11)/10
def load():
    with np.load(ROOT/'statistics.npz') as f:d=dict(f)
    meta=json.loads((ROOT/'ranges.json').read_text(encoding='utf8'))
    d.update(q=np.abs(d['corr']),state=np.array([meta[str(t)]['info']['state'] for t in d['trial']]))
    return d
def write(name,rows):
    with (ROOT/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)

def simplex(S):
    M=S.mean(axis=0)+np.eye(8)*1.e-6
    cost=np.inf
    for n in range(1,9):
        for idx in itertools.combinations(range(8),n):
            v=np.linalg.solve(M[np.ix_(idx,idx)],np.ones(n))
            if v.min()>=0 and 1/v.sum()<cost:
                cost=1/v.sum()
                best=np.zeros(8)
                best[list(idx)]=v*cost
    return best

def identify(S,q,trial,states=None):
    denom=S[:,2,2].sum()
    fit=dict(legacy=[])
    fit.update({k:[] for k in NETS})
    for j,threshold in enumerate(THRESH):
        group=(q>=.95)==j
        old=simplex(S[group] if group.any() else S)
        fit['legacy'].append(old.tolist())
        directions=np.vstack([DICTIONARY,old])-BASE
        u=np.repeat(directions,len(STEPS),0)*np.tile(STEPS,len(directions))[:,None]
        h=(q[None,:]>=threshold[:,None]) if j else (q[None,:]<threshold[:,None])
        count=h.sum(1)
        usable=(count>=30)&np.array([len(np.unique(trial[ix]))>=3 for ix in h])
        size=np.maximum(1,count[:,None])
        A=np.einsum('ni,bij,nj->bn',u,S,u,optimize=True)
        B=2*S[:,2,:]@u.T
        d=A+B
        W=h.astype(float)
        # Each component uses the common full-training denominator. The two
        # supports are disjoint for every admissible threshold pair.
        improve=-(W@d)/denom
        effective=(W@(d<0))/len(q)
        errors=(W@(d>0))/size
        stop=(W@np.maximum(d-.02,0.))/size
        feasible=usable[:,None]&((W@(A<=0))==0)
        # Supplementary experiment only. At inference the gate still uses q alone.
        if states is not None:
            for state in np.unique(states):
                subset=W*(states==state)[None,:]
                denom_group=np.maximum(1,subset.sum(1,keepdims=True))
                errors=np.maximum(errors,(subset@(d>0))/denom_group)
                stop=np.maximum(stop,(subset@np.maximum(d-.02,0.))/denom_group)
        for name,(freq,sev,bonus) in NETS.items():
            good=feasible.copy()
            if freq:good&=errors<=.05
            if sev:good&=stop<=.0008
            rewards=np.where(good,improve+bonus*effective,-np.inf)
            i,k=np.unravel_index(rewards.argmax(),rewards.shape)
            if rewards[i,k]<=0:
                item=dict(theta=None,idx=None,w=BASE.tolist(),score=0.,n=0,risk=None,stop=None)
            else:
                item=dict(theta=float(threshold[i]),idx=int(k),w=(BASE+u[k]).tolist(),
                          score=float(rewards[i,k]),n=int(count[i]),risk=float(errors[i,k]),stop=float(stop[i,k]))
            fit[name].append(item)
    return fit

def infer(fit,q,method):
    """Only pre-gap |corr(A,C)| and the trained parameters are used online."""
    q=np.atleast_1d(np.asarray(q,float))
    if method in FIXED:return np.tile(FIXED[method],(len(q),1))
    if method=='half_gate':return np.where((q<.50)[:,None],I[6],BASE)
    if method=='legacy':return np.asarray(fit['legacy'])[(q>=.95).astype(int)]
    w=np.tile(BASE,(len(q),1))
    for k,head in enumerate(fit[method]):
        if head['theta'] is not None:
            mask=q>=head['theta'] if k else q<head['theta']
            w[mask]=head['w']
    return w

def coefficients(S,w):
    u=w-BASE
    mat=np.einsum('bij,bj->bi',S,u)
    return np.sum(mat*u,1),2*mat[:,2]

def tail(x):
    if not len(x):return np.nan
    k=len(x)//100
    z=np.sort(x)[::-1]
    return (z[:k].sum()+(len(x)%100)/100*z[k])/(len(x)/100.)

def limit(S,w):
    a,b=coefficients(S,w)
    ix=a>0.
    a,b=a[ix],b[ix]
    if not len(a) or np.mean(b>=0)>.05:return 0.
    def admissible(g):
        slope=g*a+b
        return (slope>0).mean()<=.05 and tail(g*slope)<=.1
    if admissible(1):return 1.
    lo,hi=0.,1.
    for _ in range(55):
        g=(lo+hi)/2
        if admissible(g):lo=g
        else:hi=g
    # Leave floating-point headroom when an inner trajectory is exactly tied.
    return lo*(1.-1.e-10)

def summary(a,b,g,base):
    active=(a>0)&(g>0)
    delta=g*(g*a+b)
    n=int(active.sum())
    co=int((delta<0).sum());bad=int((delta>0).sum())
    return dict(n=len(g),active=n,coverage=active.mean(),improved=co,effective=co/len(g),
            meaningful=(delta<-.02).mean(),errors=bad,wrong=bad/n if n else np.nan,
            tail=tail(delta[active]),exceed02=int((delta>.02).sum()),exceed10=int((delta>.10).sum()),
            max_delta=delta.max(),base=base.mean(),loss=(base+delta).mean(),
            gain=-100*delta.mean()/base.mean(),gain_active=-100*delta.sum()/base[active].sum() if n else np.nan)

def run():
    d=load();S=d['S'];q=d['q'];t=d['trial'];base=S[:,2,2]
    cache={};plans=[];cal_rows=[];windows=[];rows=[]
    def fit(ids):
        key='-'.join(str(x) for x in sorted(ids))
        if key not in cache:
            ix=np.isin(t,ids)
            cache[key]=identify(S[ix],q[ix],t[ix])
        return key
    for scheme in ['old','outer']:
        labels=[OLD[2]] if scheme=='old' else [[i] for i in TRIALS]
        scores={m:np.zeros((len(t),3)) for m in METHODS}
        for test in labels:
            ids=OLD[0] if scheme=='old' else [i for i in TRIALS if i not in test]
            hold=OLD[1] if scheme=='old' else ids
            train=fit(ids)
            inner={j:(train if scheme=='old' else fit([i for i in ids if i!=j])) for j in hold}
            plans.append(dict(scheme=scheme,test=test,train=train,inner=inner))
            ix=np.isin(t,test)
            cal=np.isin(t,hold)
            for m in METHODS:
                w=infer(cache[train],q[ix],m)
                wi=np.empty((cal.sum(),8))
                for j in hold:
                    mask=t[cal]==j
                    wi[mask]=infer(cache[inner[j]],q[cal][mask],m)
                gamma=limit(S[cal],wi)
                a,b=coefficients(S[cal],wi)
                cal_rows.append(dict(scheme=scheme,fold=int(test[0]) if scheme=='outer' else 0,
                    method=m,gamma=gamma,**summary(a,b,np.ones_like(a),base[cal])))
                a,b=coefficients(S[ix],w)
                scores[m][ix]=np.column_stack([a,b,np.full(len(a),gamma)])
        test=np.isin(t,np.concatenate(labels))
        groups={'all':test}
        groups.update({k:test&(d['state']==k) for k in ('Baseline','Damaged')})
        groups.update({f't{j}':t==j for j in np.unique(t[test])})
        for m,z in scores.items():
            a,b,g=z.T
            for j in np.flatnonzero(test):
                windows.append(dict(scheme=scheme,method=m,trial=t[j],offset=d['end'][j],q=q[j],state=d['state'][j],
                                A=a[j],B=b[j],base=base[j],gamma=g[j],raw_delta=a[j]+b[j],scaled_delta=g[j]*(a[j]*g[j]+b[j])))
            for policy,s in [('raw',np.ones_like(a)),('calibrated',g)]:
                for k,ix in groups.items():
                    row=dict(scheme=scheme,method=m,policy=policy,group=k,**summary(a[ix],b[ix],s[ix],base[ix]))
                    rows.append(row)
                    if k=='all':
                        print(scheme,m,policy,*[round(float(row[n]),5) for n in
                            ('active','improved','effective','wrong','tail','loss','gain')],flush=True)
    write('calibration',cal_rows);write('windows',windows);write('summary',rows)
    (ROOT/'models.json').write_text(json.dumps(dict(plans=plans,models=cache),indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
