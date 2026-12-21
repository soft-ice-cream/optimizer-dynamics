"""A resonant mean orbit in nonsingular complex coordinates plus a shared Gaussian residual.
The deterministic orbit can be inaccurate without biasing the control-variate subtraction.
"""
from control import *
sys.path.insert(0,str(ROOT.parent))
from audit_control.cartesian import surrogate as cartesian
from audit_control.deterministic import trajectory as full_deterministic
from copy import deepcopy
def orbit(par,start,eps=EPS,grid=GRID,attenuate=True):
    """Exact linear half steps and a midpoint step for the resonant drift per period."""
    g=par['gamma'];w=par['delta']
    k=1j*par['kappa']/np.sqrt(2.)
    q=4*par['clock']**2*(~par['shared']) if attenuate else np.zeros(len(g))
    def rhs(u,t):
        c=k*np.exp(-q*t)
        a,b=u.T
        return np.column_stack([c*a.conj()*b,.5*c*a*a])
    z=start.astype(complex)
    half=np.exp(.5*eps*np.column_stack((-g[:,0],-g[:,1]+1j*w)))
    traj=[]
    for j in range(1,1+max(grid)):
        tau=(j-1)*eps
        u=z*half
        z=half*(u+eps*rhs(u+eps*.5*rhs(u,tau),tau+.5*eps))
        if j in grid:traj.append(z.copy())
    return np.stack(traj,1)
def controls(par,start,g,noise,grid=GRID,eps=EPS,with_flow=True):
    times={}
    out={}
    def call(key,fn):
        t=time.perf_counter()
        r=fn()
        times[key]=time.perf_counter()-t
        return r
    trajectories={'cart':None,'orbit':call('slow_drift',lambda:orbit(par,start,eps,grid))}
    if with_flow:trajectories['flow']=call('full_drift',lambda:full_deterministic(par,start,eps=eps,grid=grid))
    for key,curve in trajectories.items():
        out[key]=call(key+'_noise',lambda:cartesian(par,start,deepcopy(g),noise,trajectory=curve,grid=grid,eps=eps))
    return out,times
def train():
    n,seed=PLAN['train']
    with np.load(WORK/'hidden_train.npz') as f:par=dict(f)
    z=par.pop('clean')[:,H-1].astype(complex)
    y=labels(read_phys('train')['z'][:,H-1+GRID].astype(complex))
    g,noise=normals(par,seed+1,seed+2,H-1,20)
    controls_,times=controls(par,z,g,noise)
    targets={key:(y+mu-m0).astype('complex64') for key,(mu,m0) in controls_.items()}
    targets['orbitmean']=controls_['orbit'][0].astype('complex64')
    assert all(np.isfinite(m).all() for m in targets.values())
    np.savez_compressed(WORK/'train_orbit.npz',**targets)
    # Confirm that integrating the averaged, zero-coupling envelope reproduces the OU skeleton.
    m=~par['nonlinear']
    tag=np.max(abs(targets['cart'][m]-targets['orbit'][m]))
    assert tag<1.e-5
    return dict(n=n,times=times,zero_kappa_max_deviation=float(tag))
def repeat(n=96,copies=384,grid=GRID,seed=522710,eps=EPS,small=False):
    with np.load(WORK/'hidden_train.npz') as f:
        z=f['clean'][:n,H-1]
        if small:z=z*.07
        par={k:np.repeat(f[k][:n],copies,axis=0) for k in f.files if k!='clean'}
    z=np.repeat(z,copies,axis=0).astype(complex)
    par.update(q=np.sqrt(2.)*z.real,p=-np.sqrt(2.)*z.imag)
    frames=max(grid)+1
    t0=time.perf_counter()
    obs=simulate(par,seed,eps=eps,frames=frames)[:,grid]
    t1=time.perf_counter()
    g=np.random.default_rng(seed)
    meas=np.random.default_rng(seed+1)
    shape=(len(z),frames,2)
    noise=par['sigma'][:,None,:]*(meas.normal(size=shape)+1j*meas.normal(size=shape))[:,grid]
    y=labels(obs+noise)
    results,times=controls(par,z,g,noise,grid,eps)
    times['full']=t1-t0
    targets={key:y+mu-m0 for key,(mu,m0) in results.items()}
    targets.update(plain=y,orbitmean=results['orbit'][0])
    if np.array_equal(grid,GRID):
        frozen=surrogate(par,z,g,noise,eps=eps)
        targets.update(corrections(y,frozen))
        mu=frozen['avg'][0]
    else:mu=results['orbit'][0]
    A,B,C=mu.transpose(2,0,1)
    g0=(C-B*A.conj())/(1-abs(A)**2+.02)
    d0=B-g0*A
    masks={'all':np.ones(n,bool)}
    for shared in (0,1):
        for coupled in (0,1):
            mask=((par['shared']==shared)&(par['nonlinear']==coupled))[::copies]
            masks['clock%d_kappa%d'%(shared,coupled)]=mask
    def cube(x):return x.reshape(n,copies,*x.shape[1:])
    records={}
    for name,m in targets.items():
        v=cube(m).var(1,ddof=1)
        grad=cube(gradient(m,d0,g0)).var(1,ddof=1)
        corr=cube(m-y)
        bias=abs(corr.mean(1))**2-corr.var(1,ddof=1)/copies
        err=(m-y).mean(0)
        se=np.sqrt(corr.var(1,ddof=1).sum(0)/copies)/n
        dev=float(abs(err/np.where(se<1.e-12,1.,se)).max())
        if name not in ('mean','orbitmean','plain'):assert dev<5.5,(name,dev)
        records[name]={'max_abs_z':dev}
        for key,mask in masks.items():
            if not mask.any():continue
            records[name][key]=dict(n=int(mask.sum()),var=float(v[mask].mean()),grad=float(grad[mask].mean()),
               grad_h=grad[mask].mean((0,2)).tolist(),var_h=v[mask].mean((0,2)).tolist(),
               var_abc=v[mask].mean((0,1)).tolist(),bias2=float(bias[mask].mean()))
    return dict(n=n,copies=copies,grid=list(map(int,grid)),epsilon=eps,small=small,seed=seed,
                times=times,metrics=records)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels',action='store_true')
    p.add_argument('--tests',action='store_true')
    a=p.parse_args()
    if a.labels:
        tr=train()
        print(tr,flush=True)
        (ROOT/'orbit_train.json').write_text(json.dumps(tr,indent=2))
    if a.tests:
        for key,kw in [('standard',{}),('small',dict(n=96,copies=128,seed=555012,small=True)),
                    ('slow',dict(n=96,copies=128,seed=555048,grid=np.array([5,10,20,40])))]:
            run=repeat(**kw)
            (ROOT/f'orbit_{key}.json').write_text(json.dumps(run,indent=2))
            print(key,[(m,round(row['all']['grad'],6)) for m,row in run['metrics'].items()],flush=True)
