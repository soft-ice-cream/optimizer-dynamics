"""Preliminary comparison of static multiple-try proposals."""
from common import np,time,save
import ends_geo_pf_twist as pf
import ends_geo_bound_study as study
from period_core import draws

def run():
    rows=[]
    for i in (0,1,2):
        m,K,c=study.DESIGN[i];tau=c/K
        seed=3008690000+1000*i;n=768
        d=draws(n,K,m,seed)
        settings=(('mixture',1.,12),('mixture',1.,64),('positive',1.,12),
                  ('positive',1.,64),('middle',1.,64),('positive',.75,64))
        for method,power,pool in settings:
            t0=time.perf_counter()
            b=pf.bank(d,m,tau,seed+1,count=9,pool=pool,law=method,power=power,chunk=16)
            dt=time.perf_counter()-t0
            if method=='mixture'and pool==12:f=study.base(b['y'],m,tau)
            r=b['label']
            gap=study.bound.gain(r)-study.bound.reward(f,r)
            if method=='mixture'and pool==12:old=gap
            corr=(r-b['raw'])*r
            row=dict(m=m,K=K,c=c,method=method,power=power,pool=pool,gap=gap.mean(),
               se=gap.std()/np.sqrt(n),improvement=(old-gap).mean(),se_change=(old-gap).std()/np.sqrt(n),
               projection=corr.mean(),se_proj=corr.std()/np.sqrt(n),neff=b['neff'].mean(),
               stay=b['static_anchor'].mean(),sec=dt)
            rows.append(row)
            print(*[float('%.5g'%k) if j>5 else k for j,k in enumerate(row.values())],flush=True)
            save('ends_geo_pf_twist_dev',rows)
if __name__=='__main__':run()
