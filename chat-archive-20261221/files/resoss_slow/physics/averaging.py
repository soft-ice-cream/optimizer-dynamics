"""Independent quadrature of the generator, coupled step-size checks and finite-time weak diagnostics."""
from generate import *
def quadrature():
    par=setup(128,319101)
    I=(par['q']**2+par['p']**2)/2
    theta=np.arctan2(-par['p'],par['q'])
    psi=theta[:,1]-2*theta[:,0]
    shift=np.linspace(0.,2*np.pi,256,endpoint=False)
    t=theta[:,None,:]+shift[None,:,None]*np.array([1,2])
    q=np.sqrt(2*I[:,None])*np.cos(t)
    p=-np.sqrt(2*I[:,None])*np.sin(t)
    kap=par['kappa']
    det=par['delta']
    c=par['gamma'];T=par['force'];s=par['clock']
    A=np.stack([2*q[:,:,0]*q[:,:,1],q[:,:,0]**2],-1)*kap[:,None,None]
    F=-2*c[:,None]*p-A
    diffusion=(4*c*T)[:,None]
    # Coordinates have no I or angle drift from the Stratonovich rotations, save detuning.
    bI=p*F+diffusion/2
    w=2*I[:,None]
    bth=-q*F/w+q*p*diffusion/w**2
    bpsi=det[:,None]+bth[:,:,1]-2*bth[:,:,0]
    gpsi=diffusion*q*q/w**2
    Dpsi=gpsi[:,:,1]+4*gpsi[:,:,0]+8*((~par['shared'])*s*s)[:,None]
    coupling=kap*I[:,0]*np.sqrt(I[:,1]/2)
    b=-2*c*(I-T)+np.stack([-2*coupling*np.sin(psi),coupling*np.sin(psi)],-1)
    ang=det+kap*(I[:,0]/(2*np.sqrt(2*I[:,1]))-np.sqrt(2*I[:,1]))*np.cos(psi)
    D=4*c[:,0]*T[:,0]/I[:,0]+c[:,1]*T[:,1]/I[:,1]+8*((~par['shared'])*s*s)
    values=dict(hamiltonian=(kap[:,None]*q[:,:,0]**2*q[:,:,1]).mean(1)-coupling*np.cos(psi),
        action_drift=bI.mean(1)-b,angle_drift=bpsi.mean(1)-ang,
        action_variance=(diffusion*p*p).mean(1)-4*c*T*I,phase_variance=Dpsi.mean(1)-D,
        mixed_covariance=(p*(-q/w)*diffusion).mean(1),
        generator=(np.exp(1j*psi[:,None])*(1j*bpsi-.5*Dpsi)).mean(1)-
               np.exp(1j*psi)*(1j*ang-.5*D))
    errs={key:float(abs(x).max()) for key,x in values.items()}
    assert max(errs.values())<5.e-13
    return errs
def averaged(par,seed,h=1.2,steps=240):
    """Itô complex quadratures after fast angle averaging, exact clock steps, midpoint coupling."""
    a=(par['q']-1j*par['p'])/np.sqrt(2)
    dt=h/steps;g=np.random.default_rng(seed)
    damping=np.exp(-dt*par['gamma'])
    noise=np.sqrt(par['force']*(1-damping*damping)/2)
    k=1j*par['kappa']/np.sqrt(2)
    def drift(x):
        v=np.empty_like(x)
        v[:,0]=k*x[:,0].conj()*x[:,1]
        v[:,1]=.5*k*x[:,0]**2+1j*par['delta']*x[:,1]
        return v
    for j in range(steps):
        eta=g.normal(size=(len(a),6))
        eta[par['shared'],1]=eta[par['shared'],0]
        a+=dt*drift(a+(.5*dt)*drift(a))
        a*=np.exp(1j*eta[:,:2]*np.array([1,2])*np.sqrt(dt)*par['clock'][:,None])
        a=damping*a+noise*(eta[:,2:4]+1j*eta[:,4:])
    return a
def moments(z):
    w=z[:,1]*z[:,0].conj()**2
    return np.column_stack([abs(z)**2,w.real,w.imag,(w/np.maximum(abs(w),1e-12)).real,
                            (w/np.maximum(abs(w),1e-12)).imag])
def weak(n=12288):
    par=setup(n,318173)
    g=np.random.default_rng(318179)
    theta=g.uniform(-np.pi,np.pi,n)
    a=np.column_stack((np.sqrt(1.3)*np.exp(1j*theta),np.sqrt(.8)*np.exp(1j*(2*theta+.8))))
    par.update(q=np.sqrt(2.)*a.real,p=-np.sqrt(2.)*a.imag,
       shared=np.ones(n,bool),gamma=np.broadcast_to([.13,.10],(n,2)).copy(),
       force=np.full((n,2),.32),kappa=np.full(n,.72),delta=np.full(n,.25),
       clock=np.full(n,1.))
    ref=moments(averaged(par,318181))
    rows=[]
    for j,eps in enumerate([.06,.03,.015]):
        frames=1+round(1.20/eps)
        z=simulate(par,318211+j,steps=32,eps=eps,frames=frames)
        alt=moments(z[:,-1])
        d=alt.mean(0)-ref.mean(0)
        se=np.sqrt((alt.var(0,ddof=1)+ref.var(0,ddof=1))/n)
        rows.append(dict(eps=eps,n=n,tau=1.2,full=alt.mean(0).tolist(),averaged=ref.mean(0).tolist(),
                difference=d.tolist(),se=se.tolist(),max_abs_z=float(abs(d/se).max())))
    return rows
def resolution():
    p=setup(2048,319191)
    fine=simulate(p,319192,steps=64)
    coarse=simulate(p,319192,steps=32,sub=2)
    def unit(z):return z/np.maximum(abs(z),1e-12)
    def rel(z):return unit(z[:,:,1])*unit(z[:,:,0]).conj()**2
    v=abs(fine-coarse)**2
    return dict(n=len(p['q']),mean_complex_mse=float(v.mean()),
                  mean_relative_phasor_mse=float(np.mean(abs(rel(fine)-rel(coarse))**2)),
                  max_mean_action_diff=float(abs((abs(fine)**2-abs(coarse)**2).mean(0)).max()))
def exact():
    """Equal marginal diffusion, no additive noise or coupling, unit amplitudes."""
    n=200000;g=np.random.default_rng(319193)
    rows=[]
    for pi in [0.,.3,.75,1.]:
        t=.48
        sigma=1.1
        eps=g.normal(size=(2,n))*sigma*np.sqrt(t)
        common=g.random(n)<pi
        x=np.exp(2j*eps[0])
        y=np.exp(2j*np.where(common,eps[0],eps[1]))
        a=b=float(np.exp(-2*sigma**2*t))
        c=pi+(1-pi)*a*b
        beta=(c-a*b)/(1-a*a)
        pred=b+beta*(x-a)
        gain=abs(y-b)**2-abs(y-pred)**2
        assert abs(beta-pi)<1e-12
        exact_value=pi*pi*(1-a*a)
        assert abs(gain.mean()-exact_value)<.01
        rows.append(dict(n=n,pi=pi,reference_mean=a,target_mean=b,relative_mean=c,
                    beta=beta,exact_value=exact_value,measured=float(gain.mean())))
    return rows
def compute(full=False):
    r=dict(quadrature=quadrature(),step=resolution(),theory=exact())
    if full:r['weak']=weak()
    return r
if __name__=='__main__':
    r=compute(True)
    print('quadrature',r['quadrature'],'step',r['step'],flush=True)
    for row in r['weak']:print(row['eps'],np.round(row['difference'],5),row['max_abs_z'])
    (ROOT/'averaging.json').write_text(json.dumps(r,indent=2))
