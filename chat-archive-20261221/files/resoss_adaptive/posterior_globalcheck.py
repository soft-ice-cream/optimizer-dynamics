"""All-replication monotonicity and complex-step check of the scored flow densities."""
from posterior_score import *
import period_external_posterior_flow as ext
def check():
    rows=[]
    for m,u in CASES:
        d=load(src(m,u));test=select(d,test=True)
        nets=get_models(m,u)
        ref=load(outputs(m,u))
        for i,k in enumerate(NAMES):
            if k not in nets:continue
            cfg=nets[k]
            method=str(cfg['method'])
            if method.startswith('exp') or method in ('spline','mdn'):continue
            coeff=pn.output(test['y'],cfg)
            bound=float(np.max(ext.lipschitz(coeff)))
            low=ext.positivity(bound,STEPS)
            assert low>0.
            zv=test['z'];val=ext.reverse(zv,coeff,STEPS)
            density=.5*(zv**2-val[:,0]**2)+val[:,1]
            cdf=ndtr(val[:,0])
            assert np.isfinite(density).all()
            expected=ref['stat'][i]
            delta=max(abs(density.mean()-expected[0]),abs(density.std(ddof=1)-expected[1]),
                      abs(density.min()-expected[2]),abs(cdf.mean()-expected[4]),
                      abs(cdf.var()-expected[5]))
            peek=max(abs(density[:128]-ref['check'][i,:,0]).max(),abs(cdf[:128]-ref['check'][i,:,1]).max())
            assert max(peek,delta)<2.e-9
            rows.append(dict(m=m,u=u,key=k,n=len(coeff),lip=bound,derivative=low,delta=delta,peek=peek))
        if m==3:print(u,len(rows),flush=True)
    save('posterior_globalcheck',rows)
    print(sum(r['n']for r in rows),min(r['derivative']for r in rows),max(r['lip']for r in rows),
        max(r['delta']for r in rows),max(r['peek']for r in rows))
if __name__=='__main__':check()
