"""Deterministic radial integration of frozen learners, including release-law shifts."""
from five_plan import *
def compute(n,i):
    prior=PRIORS[i]
    geo=fr.grid(n)if i==0 else fg.grid(n)
    r,d,w,truth=geo
    ref=fr.measures(truth,geo)
    assert abs(ref['fraction']-1.)<1.e-9 and abs(w.sum()-1)<1.e-6
    assert abs(ref['info']-[29799.528,64898.20951][i])<.01
    rows=[]
    for k in ['posterior','mills','proxy',*METHODS]:
        for u in (range(REPS) if k in METHODS else [-1]):
            model=get(trainfile(i,0,u,k))if u>=0 else None
            f=truth if k=='posterior' else coef(r,d,k,model)
            obj=fr.measures(f,geo)
            rows.append(dict(prior=prior,order=n,rep=u,method=k,**obj))
        print(prior,n,k,round(float(np.mean([x['signed']for x in rows if x['method']==k])),3),flush=True)
    return rows
def evaluate():
    tab=[]
    for i in range(2):
        for n in [12,18]:
            new=compute(n,i)
            tab+=new
    def lookup(key,ord):
        return {(x['prior'],x['method'],x['rep']):x[key]for x in tab if x['order']==ord}
    lo,hi=lookup('signed',12),lookup('signed',18)
    err={};summary=[]
    for prior in PRIORS:
        for key in ['posterior','mills','proxy',*METHODS]:
            rows=[v for v in tab if v['prior']==prior and v['method']==key and v['order']==18]
            def vals(k):return np.array([x[k]for x in rows])
            change=max(abs(hi[k]-lo[k])for k in hi if k[:2]==(prior,key))
            err[f'{prior}_{key}']=change
            summary.append(dict(prior=prior,method=key,signed=vals('signed').mean(),signed_min=vals('signed').min(),
                 max_change=change,percent=100*vals('fraction').mean(),cov=vals('cov').mean(),
                 negative=(vals('cov')<0).sum(),uncal=vals('uncalibrated').mean(),
                 mse=vals('mse').mean(),max_mse=vals('mse').max(),units=len(rows)))
    print(err)
    save('five_integral',tab);save('five_integral_means',summary)
    record('five_integral_change',err)
if __name__=='__main__':evaluate()
