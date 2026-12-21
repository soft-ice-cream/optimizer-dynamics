"""Post-test paired intervals under matched scales and calibrated scales. No strategy selection."""
from vpolicy import *
from score import cvar99
def compare(domain,reps=3000):
    d=dict(np.load(OUT/f'vtest{domain}.npz'))
    n=len(d['base'])
    rng=np.random.default_rng(206091+domain)
    scenarios={'calibrated':None,'common':.254,'training_cap':.32}
    labels=['v273','vfreq273','tuned','legacy']
    moments={}
    for key,g in scenarios.items():
        for m in labels if g is None else labels[:2]:
            s=vscales()[m]['gamma'] if g is None else g
            a,b=d[m][:,:2].T
            x=s*(s*a-2*b)
            use=np.flatnonzero(a>0)
            sort=use[np.argsort(x[use])[::-1]]
            moments[(key,m)]=(x,sort,np.empty((reps+1,4)))
    for j in range(0,reps+1,50):
        b=min(50,reps+1-j)
        counts=np.stack([np.bincount(idx,minlength=n) for idx in rng.integers(n,size=(b,n))])
        if j==0:counts[0]=1
        for x,sort,r in moments.values():
            c=counts[:,sort]
            total=c.sum(1)
            assert min(total)>0
            wrong=c[:,x[sort]>0].sum(1)
            # Only the first 160 ranked observations can have positive mass in these draws.
            tail=c[:,:160]
            assert np.all(tail.sum(1)*100>=total)
            weight=np.minimum(100*tail,np.maximum(0,total[:,None]-100*(tail.cumsum(1)-tail)))
            cv=weight@x[sort[:160]]/total
            r[j:j+b]=np.column_stack((100*wrong/total,cv,100*(total-wrong)/n,-100*(c@x[sort])/(counts@d['base'])))
            assert not (x[sort]==0).any()
            if j==0:np.testing.assert_allclose(cv[0],cvar99(x[sort]))
    rows=[]
    for (key,m),(x,order,r) in moments.items():
        out=dict(domain=domain,scenario=key,name=m)
        for k,y in enumerate(('wrong_pct','cvar','effective_pct','gain_pct')):
            for label,z in [(y,r[:,k]),('main_minus_'+y,moments[key,'v273'][2][:,k]-r[:,k])]:
                out[label]=z[0]
                out[label+'_lo'],out[label+'_hi']=np.quantile(z[1:],[.025,.975])
        rows.append(out)
    return rows
if __name__=='__main__':
    rows=compare(0)+compare(1)
    write('vdiagnosis',rows)
    for r in rows:
        if r['name']=='vfreq273':
            print(r['domain'],r['scenario'],*(round(r['main_minus_'+k+t],6) for k in ('wrong_pct','cvar','effective_pct','gain_pct') for t in ('','_lo','_hi')))
