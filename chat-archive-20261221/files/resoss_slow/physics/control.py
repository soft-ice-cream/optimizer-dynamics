"""Unbiased control of three sufficient training statistics from common random numbers.
All hidden quantities used here are simulator outputs for the training split only.
"""
from generate import *
from scipy.special import i0e,i1e
import time
H=12
GRID=np.array([1,2,4,8])
def unit(x):return x/np.where(abs(x)>0,abs(x),1.)
def labels(z):
    x,y=unit(z[...,0])**2,unit(z[...,1])
    return np.stack((x,y,y*x.conj()),-1)
def attenuation(r):
    """First two harmonics of the angle of (r,0)+N(0,Id)."""
    v=r**2*.25
    first=np.sqrt(np.pi/8)*r*(i0e(v)+i1e(v))
    second=1+np.expm1(-2*v)/np.maximum(2*v,1.e-15)
    second=np.where(v<1.e-6,v-2*v**2/3,second)
    return first,second
def check_observation():
    g=np.random.default_rng(522709)
    rows=[]
    for r in [.1,1.,3.,10.,80.]:
        n=400000
        z=unit(r+g.normal(size=n)+1j*g.normal(size=n))
        theory=attenuation(r)
        for k in (1,2):
            y=(z**k).real
            v=y.std(ddof=1)/np.sqrt(n)
            assert abs(y.mean()-theory[k-1])<5*v
            rows.append(dict(r=r,k=k,mc=float(y.mean()),theory=float(theory[k-1]),se=float(v)))
    return rows
def normals(par,dyn_seed,meas_seed,offset,frames):
    n=len(par['q'])
    g=np.random.default_rng(dyn_seed)
    steps=32
    for _ in range(offset):g.standard_normal((steps,n,4))
    meas=np.random.default_rng(meas_seed)
    shape=(n,frames,2)
    noise=par['sigma'][:,None,:]*(meas.normal(size=shape)+1j*meas.normal(size=shape))
    return g,noise[:,offset+GRID]
def local(par,z):
    I=np.maximum(abs(z)**2,1.e-8)
    psi=np.angle(z[:,1]*z[:,0].conj()**2)
    r=par['kappa']*np.cos(psi)
    b=np.column_stack((r*np.sqrt(I[:,1]/2),
             par['delta']+r*I[:,0]/(2*np.sqrt(2*I[:,1]))))
    D=par['gamma']*par['force']/I
    k=np.column_stack((par['clock'],par['clock']*2))
    return I,np.angle(z),b,D,k
def surrogate(par,start,g,noise,steps=32,eps=EPS):
    """Project each independent kick vector on the fast momentum direction.
    Projection weights depend on the starting state and clocks, never momentum noise.
    Conditional on all clock draws they have unit norm and the projected kicks are iid N(0,1).
    """
    I,phase,b,D,k=local(par,start)
    n=len(I)
    factor=np.sqrt(I)/par['sigma']
    M1,M2=attenuation(factor)
    aobs,bobs=M2[:,0,None],M1[:,1,None]
    h=eps*GRID[None,:,None]
    t=h[:,:,0]
    dt=eps/steps
    normal=np.zeros_like(I)
    drift=np.column_stack((np.zeros(n),par['delta']))
    simplified=np.zeros_like(I)
    clock=np.zeros_like(I)
    clock_track=[]
    force_track=[]
    simple_track=[]
    fast=(np.arange(steps)*W/steps)[:,None,None]*np.array([1.,2.])
    j=np.arange(steps)[:,None,None]
    for frame in range(max(GRID)):
        u=g.standard_normal((steps,n,4))
        u[:,par['shared'],3]=u[:,par['shared'],2]
        before=np.empty((steps,n,2))
        before[0]=clock
        np.cumsum(u[:-1,:,2:],axis=0,out=before[1:])
        before[1:]*=np.sqrt(dt)
        before[1:]+=clock
        clock=before[-1]+np.sqrt(dt)*u[-1,:,2:]
        angle=phase+fast+(eps*frame+dt*j)*b+before*k
        wave=np.cos(angle)
        q=(wave*wave).sum(0)**.5
        assert q.min()>1.e-10
        normal-=np.sqrt(eps)*(wave*u[:,:,:2]).sum(0)/q
        # Strict noninteracting surrogate: remove kappa from both phase and noise coupling.
        linwave=np.cos(phase+fast+(eps*frame+dt*j)*drift+before*k)
        simplified-=np.sqrt(eps)*(linwave*u[:,:,:2]).sum(0)/np.sqrt((linwave**2).sum(0))
        if frame+1 in GRID:
            clock_track.append(clock.copy());force_track.append(normal.copy())
            simple_track.append(simplified.copy())
    xclock=np.stack(clock_track,1)
    xforce=np.stack(force_track,1)
    def solve(b,D,shared,draw=True,force_path=xforce):
        det=phase[:,None]+h*b[:,None]
        # Distinct noises need not have the same variance. Do not drop their cross covariance.
        var=h*(D+k**2)[:,None]
        vr=4*var[:,:,0]+var[:,:,1]-4*t*(k.prod(1)*shared)[:,None]
        assert vr.min()>-1.e-10
        a=aobs*np.exp(2j*det[:,:,0]-2*var[:,:,0])
        y=bobs*np.exp(1j*det[:,:,1]-.5*var[:,:,1])
        c=aobs*bobs*np.exp(1j*(det[:,:,1]-2*det[:,:,0])-.5*vr)
        mu=np.stack((a,y,c),-1)
        if not draw:return mu
        obs=det+xclock*k[:,None]+force_path*np.sqrt(D)[:,None]
        z=np.sqrt(I)[:,None]*np.exp(1j*obs)+noise
        return mu,labels(z)
    main=solve(b,D,par['shared'])
    return dict(avg=main,clock=solve(drift,np.zeros_like(D),par['shared']),
            linear=solve(drift,D,par['shared'],force_path=np.stack(simple_track,1)),
            noforce=solve(b,np.zeros_like(D),par['shared']))
def corrections(y,sims):
    mu,draw=sims['avg']
    cv=y+mu-draw
    out=dict(plain=y,mean=mu,cv=cv,
        marg=np.concatenate([cv[:,:,:2],y[:,:,2:]],2),cross=np.concatenate([y[:,:,:2],cv[:,:,2:]],2))
    for key,(m,m0) in sims.items():
        if key!='avg':out[key]=y+m-m0
    return out
def train_labels():
    t=time.perf_counter()
    n,seed=PLAN['train']
    with np.load(WORK/'hidden_train.npz') as f:par=dict(f)
    clean=par.pop('clean')
    obs=read_phys('train')['z']
    g,noise=normals(par,seed+1,seed+2,H-1,20)
    assert abs(obs[:,H-1+GRID]-clean[:,H-1+GRID]-noise).max()<1.e-6
    before=time.perf_counter()
    sims=surrogate(par,clean[:,H-1],g,noise)
    after=time.perf_counter()
    y=labels(obs[:,H-1+GRID].astype(complex))
    targets=corrections(y,sims)
    # An additional independent response starting at the same hidden training state.
    z=clean[:,H-1].astype(complex)
    par.update(q=np.sqrt(2.)*z.real,p=-np.sqrt(2.)*z.imag)
    _,noise2=normals(par,531721,531722,0,9)
    start2=time.perf_counter()
    y2=labels(simulate(par,531721,frames=9)[:,GRID]+noise2)
    cost2=time.perf_counter()-start2
    targets['twice']=.5*(y+y2)
    stats={k:float(np.mean(abs(v-y)**2)) for k,v in targets.items()}
    path=WORK/'train_control.npz'
    np.savez_compressed(path,**{k:v.astype('complex64') for k,v in targets.items()})
    return dict(n=n,io_and_replay_s=before-t,surrogate_all_s=after-before,all_s=time.perf_counter()-t,
        mse_vs_observed=stats,extra_forward_s=cost2)
def gradient(m,d,g):
    # Half gradient in real and imaginary parts, at fixed complex coefficients d,g.
    A,B,C=m.transpose(2,0,1)
    return np.stack([d+g*A-B,g+d*A.conj()-C],-1)
def repeat_check(n=96,copies=384):
    """Training starts only. No evaluation or stress-set state or random stream."""
    with np.load(WORK/'hidden_train.npz') as f:
        clean=f['clean'][:n,H-1]
        par={k:np.repeat(f[k][:n],copies,axis=0) for k in f.files if k!='clean'}
    z=np.repeat(clean,copies,axis=0).astype(complex)
    par.update(q=np.sqrt(2.)*z.real,p=-np.sqrt(2.)*z.imag)
    dyn=522710;measurement=522711
    g,noise=normals(par,dyn,measurement,0,9)
    start=time.perf_counter()
    data=simulate(par,dyn,frames=9)
    regen=time.perf_counter()
    obs=data[:,GRID]+noise
    sims=surrogate(par,z,g,noise)
    timing=dict(full_forward_s=regen-start,controls_s=time.perf_counter()-regen)
    y=labels(obs)
    targets=corrections(y,sims)
    A,B,C=sims['avg'][0].transpose(2,0,1)
    # At two fixed possible points in the coefficient space, conditional on start.
    g0=(C-B*A.conj())/np.maximum(1.-abs(A)**2+.02,.02)
    d0=B-g0*A
    def bystate(x):return x.reshape(n,copies,*x.shape[1:])
    def diagnostics(x):
        return bystate(x).var(1,ddof=1).mean(0)
    rows={}
    for key,x in targets.items():
        grad=gradient(x,d0,g0)
        diff=bystate(x-y)
        var=diagnostics(x)
        err=(x-y).mean(0)
        se=np.sqrt((diff.var(1,ddof=1)/copies).sum(0))/n
        se=np.where(se>1.e-12,se,1.)
        stat=float(abs(err/se).max())
        if key not in ('mean','plain'):assert stat<5.5,(key,stat)
        rows[key]=dict(mean_var=float(var.mean()),by_matrix=var.mean(0).tolist(),by_h=var.mean(-1).tolist(),
           grad_proxy=float(diagnostics(grad).mean()),grad_zero=float(diagnostics(gradient(x,0.,0.)).mean()),
           grad_per_h=diagnostics(grad).mean(-1).tolist(),delta_mean_max=float(abs(err).max()),
           delta_z_max=stat,cond_bias2_estimate=float((abs(diff.mean(1))**2-diff.var(1,ddof=1)/copies).mean()))
    # Conditional means for full trajectories vs averaging, bias and gross effects of factorisation.
    mu=sims['avg'][0]
    truth=bystate(y).mean(1)
    groups=[]
    for common in (True,False):
        for coupled in (True,False):
            mask=(par['shared']==common)&(par['nonlinear']==coupled)
            m=mask[::copies]
            a,b,c=truth[m].transpose(2,0,1)
            pred=bystate(mu).mean(1)[m]
            groups.append(dict(common=common,coupled=coupled,n=int(m.sum()),
               joint_abs=np.mean(abs(c),0).tolist(),factor_abs=np.mean(abs(a*b),0).tolist(),
               joint_mse=np.mean(abs(c-pred[:,:,2])**2,0).tolist(),factor_mse=np.mean(abs(c-b*a.conj())**2,0).tolist(),
               linear_value=(abs(c-b*a.conj())**2/np.maximum(1-abs(a)**2,1.e-8)).mean(0).tolist()))
    return dict(n=n,repetitions=copies,metrics=rows,groups=groups,timing=timing)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick',action='store_true')
    opts=p.parse_args()
    res={'observation':check_observation(),'data':train_labels()}
    print(res['data'],flush=True)
    result=repeat_check(12,64) if opts.quick else repeat_check()
    for name,r in result['metrics'].items():
        print('%10s var %.6f grad %.6f mean delta z %.3f bias2 %.6f'%
            (name,r['mean_var'],r['grad_proxy'],r['delta_z_max'],r['cond_bias2_estimate']),flush=True)
    res['repeated']=result
    (ROOT/('control_quick.json' if opts.quick else 'control.json')).write_text(json.dumps(res,indent=2))
