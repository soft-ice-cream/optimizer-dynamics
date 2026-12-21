"""Independent CPU checks. No stored observations, weights, or holdout scores are read."""
from pathlib import Path
import os, sys, json
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from scipy.integrate import quad
from scipy.special import ive
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'physics'),str(ROOT)]
import generate as gen
import control as cv
import learn as nn
torch.set_num_threads(1)

def attenuation_integral():
    # Direct angular marginal of a displaced isotropic bivariate normal.
    err=[]
    for n in (1,2):
        for r in (.00001,.001,.05,.5,2.,3.,14.,100.):
            f=lambda rho:rho*np.exp(-.5*(rho-r)**2)*ive(n,r*rho)
            ref=quad(f,max(0,r-14),r+14,epsabs=2.e-14,epsrel=2.e-14)[0]
            err.append(abs(ref-cv.attenuation(r)[n-1]))
    assert max(err)<2.e-12
    return float(max(err))
def generated_group(n=80,rep=128,seed=130271,weak_signal=False,scale=None):
    # Unseen seeds only, independent of the training and confirmation partitions.
    par=gen.setup(n,seed)
    par['shared']=np.arange(n)%2==0
    par['nonlinear']=np.arange(n)%4<2
    r=np.random.default_rng(seed+1)
    par['kappa']=par['nonlinear']*r.uniform(.28,.96,n)*r.choice([-1,1],n)
    if weak_signal:
        par['q']*=.07
        par['p']*=.07
    if scale is not None:
        par['q']*=np.asarray(scale)
        par['p']*=np.asarray(scale)
    sim={k:np.repeat(v,rep,axis=0) for k,v in par.items()}
    z=(sim['q']-1j*sim['p'])/np.sqrt(2)
    dyn=seed+2
    obs=seed+3
    # Independently reproduce measurement noises. Do not use control.normals.
    g=np.random.default_rng(obs)
    shape=(len(z),9,2)
    meas=sim['sigma'][:,None,:]*(g.normal(size=shape)+1j*g.normal(size=shape))
    meas=meas[:,cv.GRID]
    raw=gen.simulate(sim,dyn,frames=9)[:,cv.GRID]+meas
    truth=cv.labels(raw)
    sims=cv.surrogate(sim,z,np.random.default_rng(dyn),meas)
    stripped=dict(sim,kappa=np.zeros(n*rep))
    bare=cv.surrogate(stripped,z,np.random.default_rng(dyn),meas)['avg']
    strict_error=max(abs(a-b).max() for a,b in zip(sims['linear'],bare))
    assert strict_error<1.e-12, strict_error
    control=cv.corrections(truth,sims)
    # Additional exploratory remedy after identifying weak-signal failure.
    # Both coefficients are fixed by the initial state and deterministic horizon.
    D=sim['gamma']*sim['force']/abs(z)**2
    t=gen.EPS*cv.GRID[None,:,None]
    decay=np.exp(-.5*t*np.column_stack([4*D[:,0],D[:,1],4*D[:,0]+D[:,1]])[:,None])
    control['damped']=truth+decay*(control['cv']-truth)
    control['damped_same']=truth+decay[...,2:]*(control['cv']-truth)
    prob=-np.expm1(-abs(z[:,None])**2/(sim['force'][:,None]*np.expm1(2*sim['gamma'][:,None]*t)))
    w=np.concatenate([prob,prob.prod(-1,keepdims=True)],-1)
    control['ou_prob']=truth+w*(control['cv']-truth)
    extra_noise=sim['sigma'][:,None,:]*(g.normal(size=shape)+1j*g.normal(size=shape))
    mu,aux=cv.surrogate(sim,z,np.random.default_rng(dyn+17),extra_noise[:,cv.GRID])['avg']
    control['independent']=truth+mu-aux
    # A simple, fixed d,g pair computed at time 0. The correction moments alone cannot depend on them.
    unit=z/abs(z)
    d=.4*unit[:,1,None]
    gain=.3*(unit[:,1]*unit[:,0].conj()**2)[:,None]
    def grad(y):
        a,b,c=y.transpose(2,0,1)
        return np.stack((d+gain*a-b,gain+d*a.conj()-c),-1)
    def by(x):return x.reshape(n,rep,*x.shape[1:])
    def noisy(x):
        var=np.var(by(x),axis=1,ddof=1)
        return var.mean(axis=(1,2))
    out={}
    for key in ['plain','cv','linear','clock','marg','cross','noforce','independent','damped','damped_same','ou_prob']:
        lab=control[key]
        alpha=noisy(lab)
        beta=noisy(grad(lab))
        diff=by(lab-truth)
        stderr=np.sqrt(np.mean(diff.var(1,ddof=1),axis=0)/(n*rep))
        zstat=abs(diff.mean((0,1)))/np.maximum(stderr,1.e-10)
        assert zstat.max()<5
        out[key]=dict(moment_var=alpha.mean(),grad_half_var=beta.mean(),
                     grad_half_var_coupled=beta[par['nonlinear']].mean(),
                     grad_half_var_free=beta[~par['nonlinear']].mean(),
                     largest_std_mean=float(zstat.max()))
    eff=noisy(grad(control['linear']))-noisy(grad(control['cv']))
    pair={}
    for base in ['cv','plain','damped']:
        q=noisy(grad(control[base]))-noisy(grad(control['ou_prob']))
        pair[base]=dict(reduction=float(q.mean()),se=float(q.std(ddof=1)/np.sqrt(n)))
    mask=par['nonlinear']
    assert abs(eff[~mask]).max()<1.e-14
    return dict(n=n,reps=rep,seed=seed,ou_advantage=pair,strict_linear_maxerr=float(strict_error),
                reduction_on_coupled=float(eff[mask].mean()),
                positive_coupled=int((eff[mask]>0).sum()),coupled_n=int(mask.sum()),stats=out)
def risk_checks():
    torch.manual_seed(71812)
    # Nonlinear four-point head. Test exact support, so no tolerance for Monte Carlo error.
    N=12
    x=torch.exp(2j*np.pi*torch.arange(N,dtype=torch.float64)/N)
    y=torch.exp(.4j*x.real+.3j*x.imag)
    X=torch.view_as_real(x).view(N,1,2)
    Y=torch.view_as_real(y).view(N,1,2)
    raw=torch.view_as_real(torch.stack((x,y,y*x.conj()),-1))[:,None]
    h=torch.randn(1,12,15,dtype=torch.float64).expand(N,-1,-1).clone()
    t=torch.zeros(N,1,3,dtype=torch.float64)
    # Use an arbitrary correlated surrogate to test centering.
    x0=x*x
    y0=torch.exp(-.5j*x.real+.2j*x.imag)
    control=torch.view_as_real(torch.stack((x0,y0,y0*x0.conj()),-1))[:,None]
    corr=raw+control.mean(0)-control
    checks={}
    for arch in ('affine','nonlinear','hybrid'):
        model=nn.Regressor(arch,width=12).double()
        p=list(model.parameters())
        loss=(model(h,t,X,clip=False)-Y).square().sum(-1).mean()
        risk=model.objective(h,t,X,Y,raw,raw,'plain')
        corrected=model.objective(h,t,X,Y,corr,raw,'cv')
        grads=[torch.cat([g.reshape(-1) for g in torch.autograd.grad(u,p)]) for u in (loss,risk,corrected)]
        delta=max(float((u-loss).detach().abs()) for u in (risk,corrected))
        d_grad=max(float((g-grads[0]).abs().max()) for g in grads)
        assert max(delta,d_grad)<2.e-12
        checks[arch]=dict(max_loss_offset=delta,max_gradient_offset=d_grad)
    # Aliased fifth mode on a four point grid. Unbiased, but worse variance of gradient.
    u=x.numpy()
    observed=2*.6-2*(u**5).real
    corrected=observed+2*u.real
    checks['aliasing']=dict(grad_mean=float(observed.mean()),cv_mean=float(corrected.mean()),
         grad_var=float(observed.var()),cv_var=float(corrected.var()))
    # A future-dependent control weight violates centering, even for a perfectly accurate surrogate.
    y=np.array([1.,-1.])
    checks['bad_control']=dict(plain_mse=float(np.mean((y-y)**2)),
                            cv_mse=float(np.mean((y-y)**2+2*y*(y-y.mean()))))
    return checks
if __name__=='__main__':
    res=dict(attenuation_maxerr=attenuation_integral(),risk=risk_checks(),
             regular=generated_group(),small_action=generated_group(seed=130391,weak_signal=True))
    (HERE/'checks.json').write_text(json.dumps(res,indent=2))
    print('attenuation',res['attenuation_maxerr'],'risk',res['risk'])
    for g in ('regular','small_action'):
        print(g,res[g]['strict_linear_maxerr'],res[g]['positive_coupled'],res[g]['reduction_on_coupled'])
        for method,vals in res[g]['stats'].items():print('%s %.6f %.6f %.6f %.6f %.3f'%(method,*vals.values()))
    extra=[]
    for j,scale in enumerate(((1.,1.),(.30,.30),(.07,.07),(1.,.07))):
        val=generated_group(n=96,rep=128,seed=187711+j*20,scale=scale)
        val['scale']=scale
        extra.append(val)
        print('planned',scale,[(k,round(val['stats'][k]['grad_half_var'],7)) for k in ['plain','cv','damped','ou_prob']],val['ou_advantage'])
    (HERE/'weights_check.json').write_text(json.dumps(extra,indent=2))
