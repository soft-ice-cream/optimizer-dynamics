"""Fit conditional flows and direct estimators from common physical draws."""
from posterior_plan import *
import posterior_net as pn
METHOD='force_clock/prior3'
CONTROL=['fm','fm_large','path/time','force/time','force_clock/time','minimum/prior3','exp2','exp2:force_clock','analytic']
OTHER=['path/avg3','force/prior3','force_clock/avg3','force_clock/prior0','force_clock/only',
       'minimum/time','tangent/prior3','tangent/time','exp2:path:global','exp2:force:global',
       'exp2:force_clock:global','exp2:minimum','exp4','exp4:force_clock','mdn','spline',
       'exp2_short','mdn_short','spline_short','fm_short','fm_long','fm_large_long',
       'exp2_large','spline_large','mdn_large']
NETWORK=[METHOD]+CONTROL[:-1]+OTHER
NAMES=[*NETWORK,'analytic']
def spec(name):
    method=name.split('_large')[0].split('_short')[0].split('_long')[0]
    n=LARGE if '_large'in name else N
    steps=140 if '_short'in name else (640 if '_long'in name else 320)
    cap=12. if method.startswith('exp')else 0.
    return method,n,steps,cap
def fit_case(m,u):
    import torch
    data=load(src(m,u))
    assert seed(m,u)==int(data['seed'])
    s=seed(m,u)+5000
    res={'m':m,'u':u,'seed':s,'torch':str(torch.__version__)}
    for name in np.random.default_rng(s+2).permutation(NETWORK).tolist():
        method,n,steps,cap=spec(name)
        train=select(data,n=n)
        start=time.perf_counter()
        cfg=pn.fit(train,method,s,steps=steps,cap=cap)
        cfg.update(seconds=time.perf_counter()-start,n=n)
        res[name]=cfg
    # Use safe flat file keys, with a separate table for logical method names.
    safe={k if k not in NETWORK else 'net'+str(NETWORK.index(k)):v for k,v in res.items()}
    safe['names']=np.array(NETWORK)
    dump(models(m,u),safe)
def get_models(m,u):
    w=load(models(m,u))
    assert list(w['names'])==NETWORK
    assert int(w['seed'])==seed(m,u)+5000
    return {name:w['net'+str(j)] for j,name in enumerate(NETWORK)}
def run(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    assert 0<=worker<total
    for j,(m,u) in enumerate(CASES):
        if j%total!=worker or models(m,u).exists():continue
        s=time.perf_counter()
        fit_case(m,u)
        print(m,u,round(time.perf_counter()-s,3),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
