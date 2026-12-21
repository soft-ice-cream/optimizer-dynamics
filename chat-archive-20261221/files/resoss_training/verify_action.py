"""Rebuild fixed-rule actions and outcomes from stored branches and raw choices."""
from pathlib import Path
import numpy as np
from scipy.stats import t
import csv
P=Path(__file__).resolve().parent/'out'
def read(name):
    with (P/(name+'.csv')).open(encoding='utf8')as f:return list(csv.DictReader(f))
def key(row):return tuple(int(row[k])for k in ('r','m','k'))
data={key(x):x for j in range(4) for x in read('choice_'+str(j))}
assert len(data)==108
metrics=['energy','spike','ce','acc']
table=read('actions')
D={}
for z in table:
    r,m,k=key(z)
    name=z['policy']
    f=f'{r}_{m}_{k}.npz'
    with np.load(P/('state_'+f))as h:
        b,e=float(h['beta']),float(h['eta'])
        v=h['v']@h['u']
        lam=h['hi'].mean()
        origin=h['gi'].mean()/lam
        rot=np.roots([1,e*lam-1-b,b])[0]
        Q=abs(origin-rot*(origin-v))**2
        limit=1.5*max(Q,e**2*np.var(h['gi'])/32/(1-b))
    with np.load(P/('act_'+f))as a:
        if name in ['keep','off']:go=name=='off'
        elif name=='oracle':go=a['off_ce'].astype(float).mean()<a['keep_ce'].astype(float).mean()
        else:go=float(data[(r,m,k)][name])>=.05
        assert int(z['reset'])==int(go)
        start='off_' if go else 'keep_'
        shift=a[start+'shift'].astype(float)+origin
        loss=a[start+'loss'].astype(float)
        E=np.abs(shift[1:]-rot*shift[:-1])**2
        val=[np.mean((E>limit).any(0)),np.mean((loss[1:]/loss[0]>1.10).any(0)),
             a[start+'ce'].mean(dtype=float),a[start+'acc'].mean(dtype=float)]
        assert np.allclose(val,[float(z[p])for p in metrics],rtol=1e-10,atol=1e-12)
        D[name,r,m,k]=np.array(val)
assert len(D)==len(table)==648
def seedvec(name,m):
    return np.array([np.mean([v for (n,s,i,k),v in D.items()if n==name and r==s and (m==-1 or i==m)],axis=0)for r in range(12)])
for z in read('decision_summary'):
    vals=seedvec(z['policy'],int(z['m'])).mean(0)
    assert np.allclose(vals,[float(z[p])for p in metrics],atol=1e-12,rtol=1e-10)
res=[]
for a,b in [('sde','off'),('phase','off'),('linear','off'),('phase','linear'),('sde','linear')]:
    d=seedvec(a,-1)-seedvec(b,-1)
    mean=d.mean(0)
    radius=d.std(axis=0,ddof=1)*t.ppf(.975,11)/(12**.5)
    for metric,mu,err in zip(metrics,mean,radius):
        res.append(dict(policy=a,base=b,metric=metric,difference=mu,low=mu-err,high=mu+err))
with (P/'decision_contrasts.csv').open('w',newline='',encoding='utf8')as f:
    w=csv.DictWriter(f,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
print('Verified',len(D),'policy-checkpoint pairs and',len(res),'contrasts')
