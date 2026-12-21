from compact import *
from orbit_test import SETTINGS
def speed(x,eps,lam,model,loops=5):
    methods=dict(analytic=lambda z:score(z,eps,lam),
        local=lambda z:weak(reduce_cells(components(z,eps),'split'),eps,lam),
        smaller=lambda z:project_cells(reduce_cells(components(z,eps,1),'mean'),eps,lam,1,12),
        net=lambda z:net_forward(design_fast(z,eps,lam),model),
        fast=lambda z:fast_analytic(design_fast(z,eps,lam)),
        integral=lambda z:fast_integral(contractions(z,eps,lam)))
    times={k:[] for k in methods}
    g=np.random.default_rng(603900000)
    out={}
    for j in range(loops+1):
        for k in g.permutation(list(methods)):
            t=time.perf_counter()
            y=methods[k](x)
            dt=(time.perf_counter()-t)/len(x)
            if j:times[k].append(dt)
            else:out[k]=y
    return {k:np.median(v)*1.e6 for k,v in times.items()},out
def run():
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        seed=603000000+i*100000
        x=paths(16384,seed,eps,lam,'raw')[:,0]
        z=design_fast(x,eps,lam)
        v=score(x,eps,lam)
        model=train(z,v,seed+5000)
        y=hs.measured(32768,seed+10000,eps,False,True,lam)
        clocks,_=speed(y[:2048],eps,lam,model)
        _,out=speed(y,eps,lam,model,loops=1)
        for key,w in out.items():
            scale=np.sqrt(n*2.)*w.real.mean()/np.sqrt(np.mean(abs(w)**2))
            err=np.mean(abs(w-out['analytic'])**2)/np.mean(abs(out['analytic'])**2)
            rows.append(dict(case=name,key=key,shift=scale,relative_mse=err,micro=clocks[key]))
        print(name,{r['key']:tuple(round(float(r[k]),4) for k in ('shift','relative_mse','micro')) for r in rows[-len(out):]},flush=True)
    save('compact_dev',rows)
if __name__=='__main__':run()
