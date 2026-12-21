"""Check raw trajectory events independently. Compare within-checkpoint covariances."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent/'out'
def rows(n):
    with (D/n).open(encoding='utf8')as f:return list(csv.DictReader(f))
def avg(q,k):return np.mean([a[k]for a in q])
def interval(x):
    d=t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
    return round(np.mean(x),5),round(np.mean(x)-d,5),round(np.mean(x)+d,5)
tab=[]
for steps in (32,192):
    pref='' if steps==32 else 'long_'
    summary=rows(pref+'means0.csv')
    raw=[z for j in range(4)for z in rows(pref+f'forecast_0_{j}.csv')]
    assert len(raw)==len(set((r['m'],r['r'],r['k'])for r in raw))==108
    checks=[]
    for x in raw:
        z={k:float(a)for k,a in x.items()}
        r,m,k=[int(z[a]) for a in ('r','m','k')]
        f=f'{r}_{m}_{k}.npz'
        with np.load(D/('state_'+f))as a:
            beta,eta=float(a['beta']),float(a['eta'])
            h=a['hi'].mean()
            x0=a['gi'].mean()/h
            old=x0-a['u'].dot(a['v'])
            rot=np.roots([1,eta*h-beta-1,beta])[0]
            assert rot.imag>0 and abs(np.angle(rot)-z['theta'])<1e-8
            Q0=abs(x0-old*rot)**2
            threshold=1.5*max(Q0,eta*eta*a['gi'].var()/32/(1-beta))
            assert abs(threshold-z['limit'])<1e-12
        with np.load(D/(('paths_'if steps==32 else 'extended_')+f))as a:
            q=a['shift'].astype(float)+x0
            E=(abs(q[1:]-q[:-1]*rot)**2).max(0)>threshold
            L=a['loss'].astype(float)
            J=(L[1:]/L[0]).max(0)>1.10
            for key,v in [('actual',E),('p_loss',J),('both',E&J)]:assert z[key]==v.mean()
        z['cov']=z['both']-z['actual']*z['p_loss']
        z['vE']=E.var()
        z['vL']=J.var()
        checks.append(z)
    for m in [-1,0,1,2]:
        q=[a for a in checks if m<0 or a['m']==m]
        def diff(z,t):return abs(z[t]-z['actual'])
        for method in ('linear','sde','add','phase'):
            b=next(z for z in summary if int(z['m'])==m and z['model']==method)
            assert abs(float(b['mae'])-np.mean([diff(z,method)for z in q]))<1e-10
        delta=[np.mean([diff(z,'phase')-diff(z,'linear') for z in q if z['r']==r])for r in range(12)]
        corr=avg(q,'cov')/np.sqrt(avg(q,'vE')*avg(q,'vL'))
        def dev(k):return np.mean([abs(a['linear']-a[k])for a in q])
        line=dict(steps=steps,m=m,n=len(q),cycles=np.median([a['window_turns']for a in q]),
                  empiricalE=avg(q,'actual'),empiricalL=avg(q,'p_loss'),
                  within_corr=corr,phase_vs_local=dev('phase'),sde_vs_local=dev('sde'),local_vs_actual=dev('actual'),
                  saturation=sum(a['actual']>=.95 for a in q))
        tab.append(line)
        print(steps,m,'cycles, E, L, corr, phase-vs-local, sde-vs-local, local-vs-actual, >=95%',*[round(v,4)for v in list(line.values())[3:]],'delta',interval(delta))
with (D/'audit.csv').open('w',encoding='utf8',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(tab[0]))
    w.writeheader();w.writerows(tab)
print('PASS')
