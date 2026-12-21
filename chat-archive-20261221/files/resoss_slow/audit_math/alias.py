"""Why three deterministic substeps can be closer than four to the resonant drift."""
from pathlib import Path
import os,sys,json
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'physics'),str(ROOT)]
import numpy as np
import generate as gen
import orbit
from audit_control.deterministic import trajectory
def perturbation(z,par,alpha):
    phase=np.exp(1j*alpha*np.array([1.,2.]))
    v=z*phase
    q=np.sqrt(2.)*v.real
    p=-np.sqrt(2.)*v.imag
    dV=par['kappa'][:,None]*np.column_stack((2*q[:,0]*q[:,1],q[:,0]**2))
    F=-2*par['gamma']*p-dV
    field=(-1j/np.sqrt(2.))*F*phase.conj()
    field[:,1]+=1j*par['delta']*z[:,1]
    return field
def average(z,par):
    a,b=z.T
    g=par['gamma'];k=1j*par['kappa']/np.sqrt(2.)
    return np.column_stack((-g[:,0]*a+k*a.conj()*b,(-g[:,1]+1j*par['delta'])*b+.5*k*a*a))
def rms(x):return float(np.sqrt((abs(x)**2).mean()))
def main():
    n=768
    seed=3982017
    par=gen.setup(n,seed)
    z=(par['q']-1j*par['p'])/np.sqrt(2.)
    target=average(z,par)
    grid=2*np.pi*np.arange(64)/64
    samples=np.stack([perturbation(z,par,a) for a in grid])
    fourier=np.fft.fft(samples,axis=0)/len(grid)
    modes=np.rint(np.fft.fftfreq(len(grid))*len(grid)).astype(int)
    support=[[int(m) for m,v in zip(modes,fourier) if abs(v[:,j]).max()>1.e-12] for j in range(2)]
    assert list(map(set,support))==[{0,-2,2,-4},{0,-2,-4}]
    epsilons=.06/2.**np.arange(8)
    baseline={eps:orbit.orbit(par,z,eps,grid=(1,))[:,0] for eps in epsilons}
    rows={}
    for steps in [1,2,3,4,5,6,7,8,16,32]:
        angles=2*np.pi*np.arange(steps)/steps
        discrete=np.mean([perturbation(z,par,a) for a in angles],axis=0)
        alias=discrete-target
        predicted=fourier[(modes!=0)&(modes%steps==0)].sum(0)
        assert abs(alias-predicted).max()<1.e-12
        errs=[]
        consistency=[]
        for eps in epsilons:
            step=trajectory(par,z,steps=steps,eps=eps,grid=(1,))[:,0]
            diff=step-baseline[eps]
            errs.append(rms(diff))
            consistency.append(rms(diff/eps-alias))
        slope=float(np.polyfit(np.log(epsilons[-4:]),np.log(errs[-4:]),1)[0])
        assert abs(slope-(1 if 4%steps==0 else 2))<.02
        assert consistency[-1]<.002
        rows[str(steps)]=dict(alias_rms=rms(alias),small_eps_order=slope,error=errs,
                              normalized_remainder=consistency)
        print(steps,'%.3e %.3f %.3e %.3e'%(rms(alias),slope,errs[0],errs[-1]))
    result=dict(n=n,seed=seed,modes=support,eps=epsilons.tolist(),rows=rows)
    (HERE/'alias.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
