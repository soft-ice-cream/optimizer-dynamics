"""Short CPU checks for the deterministic and stochastic Cartesian implementations."""
import os
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from cartesian import *
from deterministic import trajectory
from piecewise import shift
from generate import simulate
from scipy.special import ive
from scipy.integrate import quad
import json,time

def check():
    out={}
    g=np.random.default_rng(513913)
    n=512
    # Whitening formula independently compared with spectral square-root map.
    x=g.normal(size=(n,2,2))
    S=x@x.transpose(0,2,1)+.01*np.eye(2)
    d,Q=np.linalg.eigh(S)
    v=S.trace(axis1=1,axis2=2)/2
    W0=(Q*(v[:,None]/d)[:,None,:]**.5)@Q.transpose(0,2,1)
    def white(z):
        f=whiten(*z,S[:,0,0],S[:,0,1],S[:,1,1],v)
        return np.stack((f.real,f.imag),-1)
    W1=np.stack([white([1.,0.]),white([0.,1.])],-1)
    out['white_vs_eigh']=float(abs(W1-W0).max())
    out['covariance_error']=float(abs(W1@S@W1.transpose(0,2,1)-v[:,None,None]*np.eye(2)).max())
    # Integrate the radial density times the kth angular Fourier coefficient directly.
    err=[]
    for r in [0.,1.e-5,.01,.1,.3,.7,1.,3.,10.,60.,100.]:
        for k in (1,2):
            y=quad(lambda s:s*np.exp(-.5*(s-r)**2)*ive(k,s*r),
                   max(0.,r-15.),r+15.,epsabs=1.e-13,epsrel=1.e-13)[0]
            err.append(abs(y-attenuation(r)[k-1]))
    out['projected_normal_integral']=float(max(err))
    with np.load(WORK/'hidden_train.npz') as f:
        p={k:f[k][:n] for k in f.files if k!='clean'}
        z=f['clean'][:n,H-1].astype(complex)
    p.update(q=np.sqrt(2)*z.real,p=-np.sqrt(2)*z.imag)
    no=dict(p,force=p['force']*0,clock=p['clock']*0)
    for s in (8,32):
        ref=simulate(no,514201,steps=s,frames=9)[:,GRID]
        out['deterministic_steps'+str(s)]=float(abs(trajectory(p,z,steps=s)-ref).max())
    # Optional deterministic path with linear damping is identical to the default.
    h=EPS*GRID[None,:,None]
    rate=np.column_stack((np.zeros(n),p['delta']))
    curve=z[:,None]*np.exp(h*(-p['gamma']+1j*rate)[:,None])
    def aux(**kw):
        rng,noise=normals(p,514219,514223,0,9)
        return surrogate(p,z,rng,noise,**kw)
    out['custom_linear_error']=float(abs(np.asarray(aux(trajectory=curve))-np.asarray(aux())).max())
    # A supplied one-step function is identical to calling the same local skeleton internally.
    def local(p,z,eps):return trajectory(p,z,steps=8,eps=eps,grid=(1,))[:,0]
    def rec(**kw):
        rng,noise=normals(p,514219,514223,0,9)
        return shift(p,z,rng,noise,**kw)
    out['step_interface_error']=float(abs(rec(sksteps=8)-rec(stepfn=local)).max())
    assert max(out.values())<1.e-10,out
    return out

def costs(n=2048):
    with np.load(WORK/'hidden_train.npz') as f:
        par={k:f[k][:n] for k in f.files if k!='clean'}
        z=f['clean'][:n,H-1].astype(complex)
    par.update(q=np.sqrt(2)*z.real,p=-np.sqrt(2)*z.imag)
    rng,noise=normals(par,551617,551618,0,9)
    def full():return simulate(par,551617,frames=9)
    def cart():return surrogate(par,z,np.random.default_rng(551617),noise)
    def flow():return surrogate(par,z,np.random.default_rng(551617),noise,trajectory=trajectory(par,z,steps=8))
    def rec():return shift(par,z,np.random.default_rng(551617),noise,sksteps=8)
    times={name:[] for name in ('full','cart','flow','rec')}
    for k in range(4):
        for f in (full,cart,flow,rec):
            t=time.perf_counter()
            f()
            elapsed=time.perf_counter()-t
            if k:times[f.__name__].append(elapsed)
    return dict(n=n,s=times,median_s={k:float(np.median(v)) for k,v in times.items()})
if __name__=='__main__':
    output=dict(checks=check(),costs=costs())
    print(output)
    (Path(__file__).parent/'checks.json').write_text(json.dumps(output,indent=2))
