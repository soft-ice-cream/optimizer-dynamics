"""Training-only deterministic quadrature audit. No learned weights, no held-out states."""
import time,json
from pathlib import Path
from cartesian import W,EPS,GRID,PLAN,WORK,H,normals,labels
from deterministic import trajectory
from piecewise import shift
import numpy as np

def audit():
    with np.load(WORK/'hidden_train.npz') as f:
        par={k:f[k][:2048] for k in f.files if k!='clean'}
        start=f['clean'][:2048,H-1].astype(complex)
    result=[]
    for eps in [.06,.03,.015,.0075]:
        ref=trajectory(par,start,steps=128,eps=eps)
        for steps in [1,2,3,4,5,6,8,32]:
            z=trajectory(par,start,steps=steps,eps=eps)
            delta=abs(z-ref)**2
            nonlinear=par['nonlinear']
            result.append(dict(eps=eps,steps=steps,rms1=float(np.sqrt(delta[nonlinear,0].mean())),
                rms8=float(np.sqrt(delta[nonlinear,-1].mean())),rms1_zero_k=float(np.sqrt(delta[~nonlinear,0].mean()))))
    return result
def variance():
    from generate import simulate
    n=64
    copies=96
    offset=2048
    seed=593722
    with np.load(WORK/'hidden_train.npz') as f:
        ix=slice(offset,offset+n)
        par={k:np.repeat(f[k][ix],copies,axis=0) for k in f.files if k!='clean'}
        start=np.repeat(f['clean'][ix,H-1],copies,axis=0).astype(complex)
    par.update(q=np.sqrt(2.)*start.real,p=-np.sqrt(2.)*start.imag)
    rng,noise=normals(par,seed,seed+1,0,9)
    raw=labels(simulate(par,seed,frames=9)[:,GRID]+noise)
    result=[]
    for steps in [0,1,2,3,4,5,8,32]:
        t=time.perf_counter()
        corrected=raw+shift(par,start,np.random.default_rng(seed),noise,sksteps=steps)
        runtime=time.perf_counter()-t
        v=corrected.reshape(n,copies,4,3).var(1,ddof=1).mean((1,2))
        result.append(dict(steps=steps,var=float(v.mean()),runtime=runtime))
    return dict(n=n,copies=copies,offset=offset,seed=seed,result=result)
if __name__=='__main__':
    v=variance()
    diag=audit()
    for item in v['result']:
        k=item['steps']
        e=[r['rms1'] for r in diag if r['steps']==k]
        print(k,round(item['var'],7),[round(y,7) for y in e])
    (Path(__file__).parent/'resolution.json').write_text(json.dumps(dict(drift=diag,study=v),indent=2))
