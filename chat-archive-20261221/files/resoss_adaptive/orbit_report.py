"""Development diagnostics only. No p values on the tuned scores."""
from orbit_net import *
from collections import defaultdict
def report():
    v=defaultdict(list)
    for k in 'ABCDEG':
        for r in range(4):
            for n in (2048,8192):
                f=f'orbit_pilot_{k}_{r}_{n}'
                if not (ROOT/(f+'.csv')).exists():continue
                for u in table(f):
                    for key in (k,('main' if k in 'ABCD'else 'other')):
                        v[(key,n,int(u['J']),int(u['steps']),int(u['id']))].append(u)
    z=[];q=defaultdict(list)
    for key,rows in v.items():
        k,n,J,step,i=key
        x=lambda s:np.mean([float(r[s])for r in rows])
        a=dict(group=k,n=n,J=J,steps=step,id=i,**trials(n)[i].__dict__,N=len(rows),
            gain=x('gain'),diff=x('diff'),raw=x('raw'))
        z.append(a)
        q[(k,n)].append(a)
    if z: save('orbit_pilot_summary',z)
    for key,rows in sorted(q.items()):
        best=max(rows,key=lambda q:q['gain'])
        none=max(q['gain']for q in rows if q['id']==0)
        ag=max((q for q in rows if q['id']!=0),key=lambda q:q['gain'])
        print(key,best['N'],best['J'],best['steps'],best['id'],*['%.4g'%(x*1000) for x in (none,ag['gain'],ag['gain']-none)])
if __name__=='__main__':report()
