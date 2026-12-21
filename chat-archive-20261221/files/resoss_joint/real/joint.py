"""Nested trial-level holdout on real, cached FIR error Gramians. No raw data or simulator."""
from pathlib import Path
import csv,itertools,json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
TRIALS=tuple(range(1,18))
D=8
F64=np.eye(D)[2]
BUDGET=.001
TOL=.02
SEV=.10
H=.00002
P=.05
OLD=([1,9,10,11,13],[2,5,8,12,14],[3,4,6,7,15,16,17])
FIXED={'fir64':F64,'fir256':np.eye(D)[4],'fir512':np.eye(D)[6],'uniform':np.ones(D)/D}
LEARNED=['legacy','joint','legacy_guard','joint_guard']

def data():
    with np.load(ROOT/'statistics.npz') as f:
        d=dict(f)
    meta=json.loads((ROOT/'ranges.json').read_text(encoding='utf8'))
    d['state']=np.array([meta[str(t)]['info']['state'] for t in d['trial']])
    d['q']=np.abs(d['corr'])
    return d

def write(name,rows):
    with (ROOT/(name+'.csv')).open('w',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def evaluate(S,w):
    return np.sum((S@w)*w,axis=1)-S[:,2,2]

def unconstrained(M):
    # Exhaustion of the 255 faces of the simplex, as in the previous experiment.
    best=np.inf
    for size in range(1,D+1):
        for sub in itertools.combinations(range(D),size):
            I=list(sub)
            v=np.linalg.solve(M[np.ix_(I,I)],np.ones(size))
            if v.min()<0:continue
            val=1/v.sum()
            if val<best:
                best=val
                opt=np.zeros(D);opt[I]=v*val
    return opt

def smooth(x):return H*np.logaddexp(0.,x/H)
def feasible(S,w):
    x=evaluate(S,w)
    return np.max(x)<=SEV and smooth(x).mean()<=BUDGET

def largest(ok):
    if ok(1.):return 1.
    assert ok(0.)
    a,b=0.,1.
    for _ in range(52):
        g=(a+b)/2
        if ok(g):a=g
        else:b=g
    return a

def solve(S):
    M=S.mean(0)+1.e-6*np.eye(D)
    u=unconstrained(M)
    if feasible(S,u):return u,u,'free'
    def cons(w):
        x=evaluate(S,w)
        return np.r_[1-smooth(x).mean()/BUDGET,(SEV-x)/SEV]
    def jac(w):
        sw=S@w
        x=sw@w-S[:,2,2]
        return -2*np.vstack([expit(x/H)@sw/(len(x)*BUDGET),sw/SEV])
    g=largest(lambda a:feasible(S,F64+a*(u-F64)))
    start=F64+.99*g*(u-F64)
    ans=minimize(lambda w:w@M@w,start,method='SLSQP',jac=lambda w:2*M@w,
        bounds=[(0.,1.)]*D,constraints=[
            {'type':'eq','fun':lambda w:w.sum()-1.,'jac':lambda w:np.ones(D)},
            {'type':'ineq','fun':cons,'jac':jac}],
        options={'ftol':1.e-11,'maxiter':400})
    status='solved' if ans.success else 'check'
    w=np.clip(ans.x,0.,1.)
    w/=w.sum()
    if not feasible(S,w):
        g=largest(lambda a:feasible(S,F64+a*(w-F64)))
        if g<.999999:status+='-scaled'
        w=F64+g*(w-F64)
    if start@M@start<w@M@w:
        w=start;status='segment'
    return u,w,status

def fit(S,q):
    labels=q>=.95
    weights={key:[] for key in ('legacy','joint')}
    status=[]
    for k in (0,1):
        mask=labels==k
        old,new,tag=solve(S[mask] if mask.any() else S)
        weights['legacy'].append(old.tolist());weights['joint'].append(new.tolist())
        status.append(tag)
    lo=q[~labels].max() if (~labels).any() else 1.
    hi=q[labels].min() if labels.any() else 0.
    return dict(**weights,lo=lo,hi=hi,status=status)

def choose(fitted,q,name):
    """This is the only inference step. q is from observed pre-gap readings."""
    if name in FIXED:return np.tile(FIXED[name],(len(q),1))
    ww=np.asarray(fitted[name.split('_')[0]])[(q>=.95).astype(int)]
    if name.endswith('_guard'):ww[(q>fitted['lo'])&(q<fitted['hi'])]=F64
    return ww

def terms(S,w):
    d=w-F64
    sd=np.einsum('nij,nj->ni',S,d)
    return np.maximum((d*sd).sum(1),0.),2*sd[:,2]

def worst(x):
    k=int(np.ceil(.01*len(x)))
    return np.partition(x,-k)[-k:].mean()

def calibrate(S,w):
    A,B=terms(S,w)
    limit=largest(lambda g:np.count_nonzero(g*(A*g+B)>TOL)<=P*len(A))
    tail=largest(lambda g:worst(g*(A*g+B))<=SEV)
    return {'full':1.,'frequency':limit,'tail':tail,'both':min(limit,tail)}

def summarize(loss,base,t):
    d=loss-base
    x=np.sort(d)[::-1]
    n=len(d);q=.01*n;k=int(q)
    w=(x[:k].sum()+(q-k)*x[k])/q
    groups=[d[t==i] for i in np.unique(t)]
    return dict(n=n,base=base.mean(),loss=loss.mean(),gain=100*(1-loss.mean()/base.mean()),
        count02=int((d>TOL+1.e-10).sum()),rate02=(d>TOL+1.e-10).mean(),
        count10=int((d>SEV+1.e-10).sum()),rate10=(d>SEV+1.e-10).mean(),
        top1=worst(d),cvar99=w,max_extra=d.max(),positive=np.maximum(d,0).mean(),
        worse=(d>1.e-10).mean(),worst_trial_average=max(x.mean() for x in groups),
        worst_trial_rate=max((x>TOL+1.e-10).mean() for x in groups))

def run():
    d=data()
    t=d['trial'];q=d['q'];S=d['S'];base=S[:,2,2]
    fits={};splits=[];counts=[];preds={}
    def train(ids):
        key='-'.join(map(str,sorted(ids)))
        if key not in fits:
            mask=np.isin(t,ids)
            fits[key]=fit(S[mask],q[mask])
        return key
    for label,test_ids in [('old',OLD[-1])]+[('outer',[i]) for i in TRIALS]:
        old=label=='old'
        train_ids=OLD[0] if old else [i for i in TRIALS if i not in test_ids]
        cal_ids=OLD[1] if old else train_ids
        main=train(train_ids)
        held={str(j):main if old else train([i for i in train_ids if i!=j]) for j in cal_ids}
        splits.append(dict(scheme=label,test=test_ids,fit=main,inner=held))
        cal=np.isin(t,cal_ids)
        test=np.isin(t,test_ids)
        for method in list(FIXED)+LEARNED:
            w=choose(fits[main],q[test],method)
            scales={'full':1.}
            if method in LEARNED:
                ww=np.empty((cal.sum(),D))
                for j in cal_ids:
                    keep=t[cal]==j
                    ww[keep]=choose(fits[held[str(j)]],q[cal][keep],method)
                scales=calibrate(S[cal],ww)
                A,B=terms(S[cal],ww)
                for policy,g in scales.items():
                    x=g*(A*g+B)
                    counts.append(dict(scheme=label,test=int(test_ids[0]) if not old else 0,
                         method=method,policy=policy,scale=g,n=len(x),
                         rate02=(x>TOL+1.e-10).mean(),top1=worst(x)))
            for policy,g in scales.items():
                final=F64+g*(w-F64)
                loss=np.einsum('ni,nij,nj->n',final,S[test],final)
                key=(label,method,policy)
                if key not in preds:preds[key]=np.full(len(t),np.nan)
                preds[key][test]=loss
    windows=[];summary=[]
    for (label,method,policy),loss in preds.items():
        select=np.isfinite(loss)
        assert select.sum()==(126 if label=='old' else 306)
        head=dict(scheme=label,method=method,policy=policy)
        for j in np.flatnonzero(select):
            windows.append(dict(**head,trial=t[j],offset=d['end'][j],state=d['state'][j],
                    corr=d['corr'][j],base=base[j],loss=loss[j],excess=loss[j]-base[j]))
        groups={'all':select,'Baseline':select&(d['state']=='Baseline'),'Damaged':select&(d['state']=='Damaged')}
        groups.update({f't{i}':t==i for i in np.unique(t[select])})
        for tag,mask in groups.items():
            row=dict(**head,group=tag,**summarize(loss[mask],base[mask],t[mask]))
            summary.append(row)
            if tag=='all':
                print(label,method,policy,*[round(float(row[k]),5) for k in ('loss','gain','count02','count10','top1','cvar99','max_extra','worst_trial_average')],flush=True)
    from collections import Counter
    print('solves',len(fits),Counter(k for x in fits.values() for k in x['status']))
    (ROOT/'fits.json').write_text(json.dumps(dict(models=fits,splits=splits),indent=2),encoding='utf8')
    write('calibration',counts)
    write('windows',windows)
    write('summary',summary)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
