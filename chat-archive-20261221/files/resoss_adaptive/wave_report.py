"""Paired errors against a finite reference, and separate truth scores."""
from wave_data import *
from curve_teach_report import prob
from scipy.special import expit

FIX=['n11','n21','n41','n81','n161']
POL=['slow','raw','peak','rough','spectrum','first']
W_METHODS=[(s,k) for s in FIX+POL for k in (SPLITS if s not in FIX[2:] else ['local'])]
W_KEYS=['exact']+[s+'_'+k for s,k in W_METHODS]
W_PAIRS=[(s+'_kernel',s+'_'+k)for s in ('n11','slow')for k in SPLITS if k!='kernel']+[
    ('slow_kernel',s+'_kernel')for s in POL[1:]+['n21']]+[('slow_kernel','peak_local'),('slow_kernel','n81_local')]
assert len(W_PAIRS)==22 and len(set(W_PAIRS))==22

def schedule(X,C,s,u):
    a={'X':X,'C':C}
    if s in FIX:return np.full(BATCH,FIX.index(s),np.int64)
    if s=='first':return teach_assign(teach_inputs(a,'first'),u['first'])
    return choose(a,s,u[s])

def assets():
    z=price_models()
    z['first']=load(teach_path('first',12288,0))
    return z

def select_batch(a,u):
    scores=[a['ref']];schedule_rows=[]
    policies={}
    for name in POL+FIX:
        j=np.column_stack([schedule(a['X'][:,l],a['C'][:,l],name,u)for l in range(2)])
        assert np.all(LEVELS[j].sum(0)==BATCH*(int(name[1:])if name in FIX else 21))
        policies[name]=j
        schedule_rows.append(dict(policy=name,**{'M'+str(int(h)):v for h,v in zip(LEVELS,np.bincount(j.ravel(),minlength=5))}))
    rr=np.arange(BATCH)[:,None];position=np.arange(2)[None,:]
    for s,k in W_METHODS:
        scores.append(a['ref']+a['err'][rr,position,SPLITS.index(k),policies[s]])
    return np.stack(scores),schedule_rows

def wcvalues(a):
    pos=a['position'];y=a['Y']
    assert pos.shape==(BATCH,)and set(pos.tolist())=={0,1}and y.shape==(BATCH,4)
    assert a['err'].shape==(BATCH,2,len(SPLITS),len(LEVELS))
    assert np.isfinite(a['err']).all() and np.isfinite(a['ref']).all()
    assert list(a['methods'])==SPLITS
    choices=parameters()
    assert np.array_equal(a['params'],np.array([choices[k]for k in SPLITS]))
    return pos
def row_metrics(scores,pos):
    i=np.arange(BATCH)
    p=scores[:,i,pos];q=scores[:,i,1-pos]
    correct=(p>q).astype(float)+.5*(p==q)
    a=expit(p-q)
    delta=abs(scores-scores[:1])
    res=dict(density=delta.mean(2),posterior=abs(a-a[:1]),truth=-np.logaddexp(0.,q-p),
             accuracy=correct,neg_brier=-(1.-a)**2,measured=p,reported=a,
             changed=(correct!=correct[:1]).astype(float),bias=p-p[:1],
             position_loss=abs(p-p[:1]),more=delta.max(2),severe=(delta>.01).mean(2))
    return res


def setup_tests(v,k):
    main=[];aux=[]
    for metric in ('density','posterior','truth','accuracy'):
        goal=-1 if metric in ('density','posterior')else 1
        tests=W_PAIRS if goal<0 else W_PAIRS+[('slow_kernel','exact'),('n11_kernel','exact')]
        for a,b in tests:
            x=v[metric][:,W_KEYS.index(a)];y=v[metric][:,W_KEYS.index(b)]
            ratio=x.mean()/y.mean()if y.mean() else 0.
            row=dict(group=k,metric=metric,first=a,second=b,mean1=x.mean(),mean2=y.mean(),ratio=ratio,
                     **contrast((x-y)*goal))
            (main if goal<0 else aux).append(row)
    return main,aux

def summarize():
    models=assets()
    allrows=[];counts=[];means=[];details={};seeds=set()
    for k in A_KEYS:
        many=[]
        for r in range(20):
            a=load(wave_path(k,r));pos=wcvalues(a)
            s=int(a['seed'])
            assert s==new_seed(k,r) and s not in seeds and str(a['k'])==k and int(a['r'])==r
            seeds.add(s)
            scores,policy=select_batch(a,models)
            assert scores.shape==(len(W_KEYS),BATCH,2)
            counts.extend([dict(group=k,r=r,**row)for row in policy])
            v=row_metrics(scores,pos)
            assert all(x.shape==(len(W_KEYS),BATCH) and np.isfinite(x).all()for x in v.values())
            many.append(v)
            for i,name in enumerate(W_KEYS):
                allrows.append(dict(group=k,r=r,name=name,**{w:b[i].mean()for w,b in v.items()},
                         worst=v['more'][i].max(),maxpost=v['posterior'][i].max()))
        details[k]={w:np.stack([x[w] for x in many])for w in many[0]}
        print(k,'checked',flush=True)
    save('wave_runs',allrows);save('wave_counts',counts)
    group_tests=[];extra=[]
    for k in ['main']+A_KEYS:
        keys=A_KEYS[:4] if k=='main' else [k]
        v={u:np.concatenate([details[q][u]for q in keys],axis=-1)for u in details[A_KEYS[0]]}
        for i,name in enumerate(W_KEYS):
            means.append(dict(group=k,name=name,**{w:b[:,i].mean()for w,b in v.items()},
                        worst=v['more'][:,i].max(),maxpost=v['posterior'][:,i].max(),
                        p99max=np.quantile(v['more'][:,i],.99),p99post=np.quantile(v['posterior'][:,i],.99)))
        p,q=setup_tests({w:u.mean(-1)for w,u in v.items()},k)
        if k=='main':primary=p;secondary=q
        else:group_tests+=p;extra+=q
    assert len(primary)==44 and len(secondary)==48 and len(group_tests)==220 and len(extra)==240
    save('wave_means',means)
    for key,rows in [('primary',primary),('secondary',secondary),('groups',group_tests),('truth_groups',extra)]:
        prob(rows);save('wave_'+key,rows)
    for a in means:
        if a['group']=='main' and (a['name'].startswith(('slow_','n11_','n21_'))or a['name'].endswith('_kernel')or a['name']=='exact'):
            print(a['name'],*[round(float(a[w]),8)for w in ('density','posterior','truth','accuracy','worst','changed')])
if __name__=='__main__':summarize()
