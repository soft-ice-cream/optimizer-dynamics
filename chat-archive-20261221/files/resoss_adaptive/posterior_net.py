"""Conditional angular flow with a compact velocity basis, and direct density baselines."""
from posterior_data import *
from scipy.special import expit,logsumexp,ndtr
NC=4
FEATURES=2*NC
def terms(x,a,degree=NC):
    # f=dx/da. The four powers multiply the mean derivative of the
    # normal-to-uniform map under the uncoupled reference prior.
    r=np.sqrt(2.-a*a)
    w=x*a/r
    poly=[np.ones_like(w),w,.5*w*w,.25*w**3]
    r0=np.exp(-.5*w*w)/r
    return np.stack([r0*f*g for f in poly[:degree] for g in (1.,2.*a*a-1.)],axis=-1)
def drift(x,a,cfg):
    b=cfg[...,::2]+(2.*a*a-1.)*cfg[...,1::2]
    r=np.sqrt(2.-a*a)
    w=x*a/r
    p=b[...,0]+w*(b[...,1]+w*(.5*b[...,2]+.25*w*b[...,3]))
    dp=b[...,1]+w*(b[...,2]+.75*w*b[...,3])
    h=np.exp(-.5*w*w)/r
    return h*p,h*(a/r)*(dp-w*p)
def transfer(x,coeff,nsteps=12,backward=True):
    if nsteps<1:raise ValueError('Need a positive step count')
    u=np.array(x,dtype=float)
    delta=(-1. if backward else 1.)/nsteps
    jac=np.zeros_like(u)
    for i in range(nsteps):
        a=1.+delta*i if backward else delta*i
        k1,d1=drift(u,a,coeff)
        k2,d2=drift(u+.5*delta*k1,a+.5*delta,coeff)
        k3,d3=drift(u+.5*delta*k2,a+.5*delta,coeff)
        k4,d4=drift(u+delta*k3,a+delta,coeff)
        u=u+delta/6.*(k1+2*k2+2*k3+k4)
        jac=jac+delta/6.*(d1+2*d2+2*d3+d4)
    if not (np.isfinite(u).all()and np.isfinite(jac).all()):raise ArithmeticError('Diverging ODE')
    return u,jac
def normals(x,cfg):
    odd,even=pr.transform(x,cfg)
    return np.stack([np.column_stack([odd,even]),np.column_stack([-odd,even])],axis=1)
def parity(method):
    if method=='spline':
        import posterior_spline
        return np.ones(3*posterior_spline.BINS+1)
    if method.startswith('exp'):return (-1.)**np.arange(1,int(method.split(':')[0][3:])+1)
    if method=='mdn':return np.repeat([1.,-1.,1.],3)
    return np.repeat([-1.,1.,-1.,1.],2)
def permute(method):
    if method=='spline':
        import posterior_spline
        return posterior_spline.indices()
    if method=='mdn':return np.arange(9).reshape(3,3)[:,::-1].ravel()
    return np.arange(len(parity(method)))
def output(x,cfg):
    v=normals(x,cfg)
    method=str(cfg['method'])
    for j in range(3):
        v=v@cfg[f'w{j}'].T+cfg[f'b{j}']
        if j<2:v*=expit(v)
    raw=.5*(v[:,0]+v[:,1][:,permute(method)]*parity(method))
    cap=float(cfg.get('cap',0.))
    return cap*np.tanh(raw/cap) if cap>0. else raw
@lru_cache(None)
def grid(k):
    u,w=np.polynomial.legendre.leggauss(k)
    return u,w*.5
def leg(x,degree=4):
    return np.polynomial.legendre.legvander(x,degree)[...,1:]
def targets(data,z,v,x,a,s,idx,method):
    if method=='fm':return v
    label,rule=method.split('/')
    l=data[label]
    if rule=='only':return s*l[idx]
    if rule=='time':
        b=time_gate(s,cross_mean(l*l)[idx]);db=0.
    elif rule in ('avg0','avg3','prior3','prior0','prior6'):
        value=np.asarray(data['energy'])
        if rule.startswith('avg'):
            # Calibrate the constant scale by cross-fit under the given prior.
            e0=float(data['amp'])**2*(2./np.pi)/np.sqrt(3.)
            value=cross_mean(l*l)/e0
        b,db=adaptive(x,v,a,s,value[idx],degree=int(rule[-1]),amp=float(data['amp']))
    else:raise KeyError(method)
    return mix(v,s,l[idx],b,db)
def prepare(data,steps,bs,seed):
    rng=np.random.default_rng(seed)
    idx=rng.integers(len(data['z']),size=(steps,bs))
    z=data['z'][idx]
    noise=rng.normal(size=idx.shape)
    t=rng.uniform(0.,np.pi/2,idx.shape)
    a=np.sin(t);s=np.cos(t)
    x=a*z+s*noise;v=s*z-a*noise
    return (z,v,x,a,s,idx)
def fit(data,method,seed,width=32,steps=320,bs=128,lr=.003,wd=.05,cap=0.):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    cfg=dict(**pr.norm(data['y']),m=int(data['m']),amp=float(data['amp']),method=method,
             seed=seed,width_hidden=width,steps=steps,bs=bs,lr=lr,wd=wd,cap=cap)
    single=lambda u:torch.as_tensor(np.asarray(u).copy(),dtype=torch.float32)
    h=single(normals(data['y'],cfg))
    sign=single(parity(method));ids=torch.as_tensor(permute(method).copy())
    model=nn.Sequential(nn.Linear(h.shape[-1],width),nn.SiLU(),nn.Linear(width,width),
                        nn.SiLU(),nn.Linear(width,len(sign)))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    def pred(i):
        a=model(h[i])
        raw=.5*(a[:,0]+a[:,1][:,ids]*sign)
        return cap*torch.tanh(raw/cap) if cap>0. else raw
    rec=prepare(data,steps,bs,seed+1)
    ix=torch.as_tensor(rec[-1].copy())
    if method.startswith('exp'):
        import posterior_moments as pm
        target=single(pm.supervise(data,method))
        pts,w=grid(32)
        integrand=single(leg(pts,len(sign)).T)
        weights=single(np.log(w))
    elif method=='spline':
        import posterior_spline
        unit=single(.5*(1.+data['theta']/cfg['amp']))
    elif method=='mdn':
        zval=single(data['z'])
    else:
        y=targets(data,*rec,method)
        cfg.update(target_moment=np.mean(y**2),target_peak=abs(y).max())
        target=single(y)
        p=single(rec[4][...,None]*terms(rec[2],rec[3]))
    for j,i in enumerate(ix):
        opt.zero_grad(set_to_none=True)
        a=pred(i)
        if method.startswith('exp'):
            loss=(torch.logsumexp(a@integrand+weights,dim=-1)-(target[i]*a).sum(-1)).mean()
        elif method=='spline':
            loss=-posterior_spline.torch_ll(a,unit[i]).mean()
        elif method=='mdn':
            l,b,c=a.chunk(3,dim=-1)
            c=2.5*torch.tanh(c/2.5)
            ll=-.5*((zval[i,None]-b)*torch.exp(-c)).square()-c
            loss=(torch.logsumexp(l,dim=-1)-torch.logsumexp(l+ll,dim=-1)).mean()
        else:
            loss=((a*p[j]).sum(-1)-target[j]).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step();sch.step()
    for j in range(3):
        cfg['w'+str(j)]=model[2*j].weight.detach().numpy().copy()
        cfg['b'+str(j)]=model[2*j].bias.detach().numpy().copy()
    with torch.no_grad():
        ref=pred(slice(0,64)).numpy()
    val=output({k:v[:64] for k,v in data['y'].items()},cfg)
    cfg.update(check=abs(val-ref).max()/(1+abs(ref).max()))
    assert cfg['check']<5.e-5
    return cfg
def gaussian_mixture(c,z):
    l,b,w=np.split(c,3,axis=-1)
    ls=2.5*np.tanh(w/2.5)
    q=l-logsumexp(l,axis=1,keepdims=True)
    u=(z[:,None]-b)*np.exp(-ls)
    gain=logsumexp(q-.5*u*u-ls,axis=-1)+.5*z*z
    pit=(np.exp(q)*ndtr(u)).sum(1)
    return gain,pit
def analytic_coeff(x):
    # These columns are the two candidate clock likelihoods in period_readout.
    return np.column_stack([x['odd'][:,5:7],x['even'][:,5:7],x['even'][:,8]])
def energy_curve(method,c,theta):
    if method.startswith('exp'):return np.einsum('ni,nki->nk',c,leg(theta,c.shape[-1]))
    if method!='analytic':raise ValueError(method)
    s=c[:,None,:2]
    h=c[:,None,2:4]
    prob=np.clip(c[:,4],1.e-12,1-1.e-12)
    prior=np.log(np.column_stack([1.-prob,prob]))
    d=theta[...,None]
    return logsumexp(prior[:,None,:]+d*s-.5*d*d*h,axis=-1)
def quadrature_density(method,c,z,amp=AMP,n=48):
    upper=erf(z/np.sqrt(2.))
    unit,w=grid(n)
    un=unit[None,:]*np.ones((len(z),1))
    get=lambda x:energy_curve(method,c,amp*x if method=='analytic' else x)
    ref=logsumexp(get(un)+np.log(w),axis=-1)
    obs=get(upper[:,None])[:,0]
    span=ndtr(z)
    left=(unit[None,:]+1.)*span[:,None]-1.
    cdf=span*np.exp(logsumexp(get(left)+np.log(w),axis=-1)-ref)
    return obs-ref,cdf
def assess(test,cfg,nsteps=12,detail=False):
    z=test['z'];amp=float(test['amp'])
    if cfg is None:
        method='analytic';c=analytic_coeff(test['y'])
    else:
        method=str(cfg['method'])
        c=output(test['y'],cfg)
    if method.startswith('exp') or method=='analytic':
        gain,pit=quadrature_density(method,c,z,amp)
    elif method=='spline':
        import posterior_spline
        gain,pit=posterior_spline.numpy(c,ndtr(z))
    elif method=='mdn':
        gain,pit=gaussian_mixture(c,z)
    else:
        r,l=transfer(z,c,nsteps=nsteps)
        gain=.5*(z*z-r*r)+l;pit=ndtr(r)
    if not (np.isfinite(gain).all() and np.isfinite(pit).all() and np.all((pit>=-1.e-6)&(pit<=1.+1.e-6))):
        raise ArithmeticError('Unstable densities')
    if detail:return gain,pit,c
    return dict(gain=gain.mean(),sd=gain.std(),pmin=gain.min(),cov90=(abs(pit-.5)<=.45).mean(),
                var_pit=pit.var(),mean_pit=pit.mean())
def development():
    import torch
    torch.set_num_threads(1)
    out=[]
    methods=['fm','path/time','path/avg3','force/time','force_clock/time','force_clock/avg3',
           'force_clock/prior0','force_clock/prior3','force_clock/only','minimum/time',
           'minimum/prior3','exp4','mdn']
    for m in (3,2,1):
        test=load(devfile(m,'hold'))
        print('manual',m,assess(test,None),flush=True)
        for u in (0,1,2):
            train=load(devfile(m,u))
            for key in methods:
                start=time.perf_counter()
                cfg=fit(train,key,int(train['seed'])+5000)
                sec=time.perf_counter()-start
                res=assess(test,cfg)
                out.append(dict(m=m,u=u,key=key,fit=sec,check=cfg['check'],moment=cfg.get('target_moment',0.),**res))
            save('posterior_net_dev',out)
            print(m,u,[(q['key'],round(float(q['gain']),4)) for q in out[-len(methods):]],flush=True)
if __name__=='__main__':development()
