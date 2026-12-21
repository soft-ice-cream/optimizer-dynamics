"""Confirmatory two-dimensional SBI study with fixed directional score ablations."""
from duo_plan import *
import duo_net as base
import duo_shared as shared
MAIN='local4'
REF=('hard','hard4','hard8','rb','rb4','rb8','teacher','path','heat','prior','local','local2','wrong','direct','analytic')
def spec(k,n=2048,steps=180,width=16):
    return dict(key=k,n=n,steps=steps,width=width)
SPECS={k:spec(k)for k in ('local4','hard','rb','teacher','path','heat','prior','local','local2','wrong',
                         'heatFixed','pathFixed','weak')}
SPECS.update(hard4=spec('hard',4096),hard8=spec('hard',8192),rb4=spec('rb',4096),rb8=spec('rb',8192,300),
             direct=spec('local4',2048,320,32),hard8Long=spec('hard',8192,300),hard8Wide=spec('hard',8192,180,32),
             rb8Short=spec('rb',8192),rb8Wide=spec('rb',8192,180,32),local4Wide=spec('local4',2048,180,32),
             local4Long=spec('local4',2048,300),local4Short=spec('local4',2048,96))
NAMES=list(SPECS)+['analytic']
def algorithm(data,k,s):
    config=SPECS[k]
    if k=='direct':return base.fit(data,seed=s,residual=False,cap=12.,nodes=20,**config)
    return shared.train(data,seed=s,**config)
def fit(m,u):
    import torch
    tr=read_data(m,u)
    s=seed(m,u)+5000
    out=dict(m=m,u=u,keys=np.array(NAMES),torch=str(torch.__version__),seed=s)
    for k in np.random.default_rng(s+27).permutation(list(SPECS)).tolist():
        t=time.perf_counter()
        cfg=algorithm(tr,k,s)
        cfg.update(seconds=time.perf_counter()-t)
        out[k]=cfg
    dump(weights(m,u),out)
def run(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    assert 0<=worker<total
    for j,(m,u)in enumerate(CASES):
        if j%total!=worker or weights(m,u).exists()or not path(m,u).exists():continue
        t=time.perf_counter();fit(m,u)
        print(j,m,u,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
