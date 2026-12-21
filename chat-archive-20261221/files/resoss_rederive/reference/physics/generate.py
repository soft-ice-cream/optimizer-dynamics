"""Direct simulation, without substituting a phase model. Common and independent clocks."""
from pathlib import Path
import sys, os, json, argparse
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent/'work'
PLAN={'train':(8192,2943103),'dev':(2048,2943113),'test':(16384,2943121),'stress':(8192,2943133)}
EPS=.06
W=2*np.pi
def setup(n,seed,stress=False):
    """Each row independent. Mode order [reference, target]."""
    g=np.random.default_rng(seed)
    shared=g.integers(0,2,n).astype(bool)
    nonlinear=g.integers(0,2,n).astype(bool)
    I=g.uniform(.45,1.85,(n,2))
    angle=g.uniform(-np.pi,np.pi,(n,2))
    q=np.sqrt(2*I)*np.cos(angle)
    p=-np.sqrt(2*I)*np.sin(angle)
    force=g.uniform(.18,.75,(n,2))*(1.4 if stress else 1.)
    gamma=g.uniform(.055,.22,(n,2))
    # Delta is a slow-time detuning.
    delta=g.uniform(-1.3,1.3,n)*(2.5 if stress else 1.)
    kappa=nonlinear*g.uniform(.28,.96,n)*g.choice([-1.,1.],n)
    clock=g.uniform(.5,1.75,n)*(1.18 if stress else 1.)
    sigma=g.uniform(.018,.16,(n,2))
    return dict(q=q,p=p,shared=shared,nonlinear=nonlinear,force=force,
                gamma=gamma,delta=delta,kappa=kappa,clock=clock,sigma=sigma)
def v_kick(p,q,c):
    p[:,0]-=2*c*q[:,0]*q[:,1]
    p[:,1]-=c*q[:,0]*q[:,0]
def rotate(q,p,phi):
    co=np.cos(phi);si=np.sin(phi)
    return q*co+p*si,p*co-q*si
def simulate(par,seed,steps=32,sub=1,eps=EPS,frames=20):
    """Split potential kick, exact OU momentum, commuting clock and free rotation, kick.
    sub=2 aggregates pairs of standard normals for a coupled coarse discretisation.
    """
    n=len(par['q'])
    q,p=par['q'].copy(),par['p'].copy()
    shared,force,gamma,det,kap,clock=(par[k] for k in ('shared','force','gamma','delta','kappa','clock'))
    dt=1/steps
    t=eps*dt
    c=.5*t*kap
    decay=np.exp(-2*gamma*t)
    amplitude=np.sqrt(force*(1-decay**2))
    beta=np.stack([clock,2*clock],axis=1)*np.sqrt(t)
    base=np.column_stack([np.full(n,W*dt),2*W*dt+t*det])
    output=np.empty((n,frames,2),complex)
    g=np.random.default_rng(seed)
    peak=0.
    for frame in range(frames):
        if frame:
            for _ in range(steps):
                u=g.standard_normal((n,4))
                if sub==2:
                    # Two fine OU innovations composed into one exact coarse OU innovation.
                    v=g.standard_normal((n,4))
                    u[:,:2]=(np.sqrt(decay)*u[:,:2]+v[:,:2])/np.sqrt(1+decay)
                    u[:,2:]=(u[:,2:]+v[:,2:])/np.sqrt(2.)
                u[shared,3]=u[shared,2]
                v_kick(p,q,c)
                p=decay*p+amplitude*u[:,:2]
                q,p=rotate(q,p,base+beta*u[:,2:])
                v_kick(p,q,c)
        output[:,frame]=(q-1j*p)/np.sqrt(2)
        peak=max(peak,float((abs(output[:,frame])**2).sum(1).max()))
    assert np.isfinite(output).all() and peak<200
    return output
def draw(split):
    n,seed=PLAN[split]
    par=setup(n,seed,stress=(split=='stress'))
    clean=simulate(par,seed+1)
    g=np.random.default_rng(seed+2)
    obs=clean+par['sigma'][:,None,:]*(g.normal(size=clean.shape)+1j*g.normal(size=clean.shape))
    # Once-per-period sampling makes nominal carrier removal exactly one.
    ids=np.arange(n)
    np.savez_compressed(WORK/f'phys_{split}.npz',z=obs.astype('complex64'),note=ids,ids=ids)
    np.savez_compressed(WORK/f'hidden_{split}.npz',clean=clean.astype('complex64'),**par)
    return dict(split=split,n=n,seed=seed,common=int(par['shared'].sum()),
                coupled=int(par['nonlinear'].sum()),max_action=float((abs(clean)**2).sum(-1).max()))
def read_phys(tag):
    with np.load(WORK/f'phys_{tag}.npz') as f:return dict(f)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['develop','holdout'])
    args=p.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    rows=[]
    for name in (['train','dev'] if args.stage=='develop' else ['test','stress']):
        rows.append(draw(name))
        print(rows[-1],flush=True)
    (ROOT/(args.stage+'.json')).write_text(json.dumps(rows,indent=2))
