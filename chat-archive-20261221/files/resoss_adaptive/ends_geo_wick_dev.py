"""Exploration of the conditional density response approximation."""
from common import np,time,save
from ends_geo_dev import DESIGN,pair,local,evaluate
from ends_geo_wick import components

def run():
    rows=[]
    for i in [9,10,11,6,7,8,3,4,5,0,1,2,15,16,17,12,13,14]:
        start=time.perf_counter()
        for u in range(16 if i<12 else 8):
            seed=3006100000+1000*i+10*u
            y,r,m,K,c,tau,s=pair(i,seed,256)
            a=local(y,m,tau)
            t=time.perf_counter()
            f,d=components(y,m,tau).T
            dt=time.perf_counter()-t
            for key,z in [('local',a),('base',f),('wick',f+d),('half',f+.5*d)]:
                h=evaluate(z,r,s)
                h.update(seconds=dt,rms=np.linalg.norm(z-f)/np.linalg.norm(f))
                rows.append(dict(i=i,m=m,K=K,c=c,u=u,seed=seed,key=key,**h))
        save('ends_geo_wick_dev',rows)
        v=lambda k,h:np.array([z[h]for z in rows if z['i']==i and z['key']==k])
        d=v('wick','gain')-v('base','gain')
        print(i,*DESIGN[i],round(time.perf_counter()-start,2),
              *[f"{k} {v(k,'gain').mean():.6f}"for k in ('local','base','wick','half')],
              'delta',d.mean(),'se',d.std(ddof=1)/np.sqrt(len(d)),flush=True)
if __name__=='__main__':run()
