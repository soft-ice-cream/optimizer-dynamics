"""Pilot of held-out raw and saturated score changes for joint neural heads."""
from period_nn import *
from period_store import load,devfile
from period_work import temp
import period_dev as pd
def variants():
    for a in (0.,1.):
        for key in ('path','hybrid','local','global','shift','coarse'):
            yield key,a,'regression'
            if key in ('global','shift','coarse'):yield key,a,'information'
        for key in ('paired','paired_third','independent'):
            for obj in ('regression','cross_entropy'):
                yield key,a,obj
def effects(obs,theta=.25):
    a=[q[:,0] for q in obs];b=[q[:,1] for q in obs]
    v=pd.assess(a);w=pd.assess(b)
    # Log-likelihood proxies, also report standardized signed power for +theta.
    plus=lambda z:(z[0]-z[1]).mean()/z[1].std()
    d=[theta*x for x in a];r=[.5*theta**2*x for x in b]
    e=[p+u-np.logaddexp(p,-p)+np.log(2.)for p,u in zip(d,r)]
    y=[np.arcsinh(x)for x in r]
    z=[p+u-np.logaddexp(p,-p)+np.log(2.)for p,u in zip(d,y)]
    return dict(signed=v['d1']*theta,plus=plus(a),joint=plus(e),sat=plus(z),
                mixed=w['shift'],sat_mix=pd.assess(y)['shift'])
def run():
    import torch
    torch.set_num_threads(1)
    out=[]
    for m in (3,2,1):
        s=1421000000+m*100000
        test=load(devfile(m,'test'))
        for u in range(3):
            train=load(temp(m,u))
            for k,a,obj in variants():
                now=time.perf_counter()
                cfg=fit(train,m,k,s+1000*u+500,correction=a,objective=obj,fair=True)
                sec=time.perf_counter()-now
                values=[predict(test[r],cfg) for r in ('p','y','n')]
                out.append(dict(m=m,u=u,key=k,a=a,obj=obj,seconds=sec,check=cfg['check'],**effects(values)))
            for k in ('analytic','radial'):
                values=[test[r][k]for r in ('p','y','n')]
                out.append(dict(m=m,u=u,key=k,a=1.,obj='exact',seconds=0.,check=0.,**effects(values)))
            print(m,u,flush=True)
            save('period_power_dev',out)
    report()
def report():
    raw=table('period_power_dev')
    rows=[]
    for m in (1,2,3):
        for k,a,obj in list(variants())+[('analytic',1.,'exact'),('radial',1.,'exact')]:
            g=[d for d in raw if int(d['m'])==m and float(d['a'])==a and d['obj']==obj and d['key']==k]
            if not g:continue
            metrics={key:np.mean([float(d[key])for d in g])for key in list(g[0])[5:]}
            rows.append(dict(m=m,key=k,a=a,obj=obj,**metrics))
    save('period_power_dev_means',rows)
if __name__=='__main__':run()
