"""Development only. Matched eight-direction comparisons."""
from common import np,save,time
from period_core import draws
import ends_geo_pf_basis_check as check
import ends_geo_pf_basis as bas
import ends_geo_bound_study as study

def run():
    rows=[]
    for i in (0,1,2,3,4,5,6,9,12,15):
        m,K,c=study.DESIGN[i];tau=c/K
        seed=3008680000+100*i;n=1024
        d=draws(n,K,m,seed)
        tic=time.perf_counter()
        b=bas.bank(d,m,tau,seed+1,diagnostic=True)
        f=study.base(b['y'],m,tau)
        print(i,*study.DESIGN[i],round(time.perf_counter()-tic,2))
        for method,r in b['labels'].items():
            gap=study.bound.gain(r)-study.bound.reward(f,r)
            if method=='resonant':ref=gap
            diff=gap-ref
            row=dict(i=i,m=m,K=K,c=c,seed=seed,n=n,method=method,
                     gap=gap.mean(),se=gap.std()/np.sqrt(n),change=diff.mean(),
                     se_change=diff.std()/np.sqrt(n),overlap=b['overlap'][method].mean())
            rows.append(row)
            print(method,'%.5g %.5g %.5g %.5g'%(row['gap'],row['change'],
                  row['se_change'],row['overlap']),flush=True)
        save('ends_geo_pf_basis_dev',rows)
if __name__=='__main__':
    check.check()
    run()
