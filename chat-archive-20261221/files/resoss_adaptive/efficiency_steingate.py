"""Cross-fitted conditional controls for comparison with physics-derived weights."""
from common import *
from posterior_gate import AMP,coupling,adaptive,mix,time_gate,basis
import period_readout as pr
import posterior_net as pn
def source_features(data):
    y=data['y']
    # Functions of the fixed observation and the teacher's static nuisance data.
    A=np.column_stack([data['energy'],data['dj']])
    b=np.log1p(A)
    c=np.column_stack([np.ones(len(A)),b,b**2*.25,np.exp(-.7*b),1./(1.+.2*A)])
    odd=np.tanh(np.column_stack([y['analytic'][:,0],data['dh']])/4.)
    return c,odd
def design(x,v,a,s,idx,chi,l,observed=True):
    # Delta_i=(s L - V)H_i(V)+H'_i(V) equals s L H_i - sqrt(i+1) H_{i+1}.
    H=basis(v,4)
    delta=s[...,None]*l[idx,None]*H[...,:4]-np.sqrt(np.arange(1,5))*H[...,1:]
    z=a*x
    p=np.tanh(.7*z)
    w=np.stack([np.ones_like(s),s*s,(s*s)**2,np.tanh(z*z/2.),s*s*np.tanh(z*z/2.)],axis=-1)
    A,B=chi
    a1=A[idx]
    if not observed:a1=a1[...,[0,1,3,5,7]]
    r=(a1[...,None]*w[...,None,:]).reshape(*x.shape,-1)
    d=p[...,None]*r
    if observed:
        add=(B[idx][...,None]*w[...,None,:]).reshape(*x.shape,-1)
        d=np.concatenate([d,add],-1);r=np.concatenate([r,p[...,None]*add],-1)
    return np.concatenate([delta[...,j:j+1]*(d if j%2 else r)for j in range(4)],-1)
def regression(data,key,seed,rec,reg=.003,draws=8,observed=True):
    L=data[key]
    n=len(L)
    # Generate independent teacher disturbances. Every fitted coefficient for a row
    # is estimated on other trajectories. Folds are by record, not minibatch index.
    c=source_features(data)
    rng=np.random.default_rng(seed+791)
    ids=np.tile(np.arange(n),draws)
    t=rng.uniform(0.,np.pi/2.,size=n*draws)
    a=np.sin(t);s=np.cos(t);eta=rng.standard_normal(len(t))
    z=data['z'][ids]
    x=a*z+s*eta;v=s*z-a*eta
    X=design(x,v,a,s,ids,c,L,observed)
    p=X.shape[1]
    grams=[];rhs=[]
    for i in range(4):
        f=ids%4==i
        Xi=X[f]
        grams.append(Xi.T@Xi);rhs.append(Xi.T@v[f])
    _,v,x,a,s,idx=rec
    out=v.copy()
    for i in range(4):
        m=idx%4==i
        A=sum(grams[j]for j in range(4)if i!=j)
        b=sum(rhs[j]for j in range(4)if i!=j)
        beta=-np.linalg.solve(A+np.eye(p)*reg*(n*draws*.75),b)
        out[m]+=design(x[m],v[m],a[m],s[m],idx[m],c,L,observed)@beta
    return out
def targets(data,method,rec,seed):
    if method.startswith('cv_'):
        return regression(data,method[3:],seed,rec)
    if method=='calibrated':
        _,v,x,a,s,idx=rec
        b,db=adaptive(x,v,a,s,.8*data['energy'][idx],degree=3)
        return mix(v,s,data['force_clock'][idx],b,db)
    if method=='static':
        _,v,x,a,s,idx=rec
        M=AMP**2*(2./np.pi)/np.sqrt(3.)*data['energy'][idx]
        return mix(v,s,data['force_clock'][idx],time_gate(s,M),0.)
    return pn.targets(data,*rec,method)
def fit(data,method,seed,width=32,steps=320,bs=128,lr=.003,wd=.05):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    cfg=dict(**pr.norm(data['y']),m=int(data['m']),amp=float(data['amp']),method=method,
             seed=seed,width_hidden=width,steps=steps,bs=bs,lr=lr,wd=wd,cap=0.)
    single=lambda u:torch.as_tensor(np.asarray(u).copy(),dtype=torch.float32)
    x=single(pn.normals(data['y'],cfg))
    sign=single(pn.parity(method))
    model=nn.Sequential(nn.Linear(x.shape[-1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,len(sign)))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    def pred(i):
        y=model(x[i])
        return .5*(y[:,0]+y[:,1]*sign)
    rec=pn.prepare(data,steps,bs,seed+1)
    ix=torch.as_tensor(rec[-1].copy())
    y=targets(data,method,rec,seed)
    if not np.isfinite(y).all():raise ArithmeticError('Bad Stein target')
    cfg.update(target_moment=np.mean(y**2),target_peak=abs(y).max())
    target=single(y)
    h=single(rec[4][...,None]*pn.terms(rec[2],rec[3]))
    for j,i in enumerate(ix):
        opt.zero_grad(set_to_none=True)
        loss=((pred(i)*h[j]).sum(-1)-target[j]).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step();sch.step()
    for j in range(3):
        cfg['w'+str(j)]=model[2*j].weight.detach().numpy().copy()
        cfg['b'+str(j)]=model[2*j].bias.detach().numpy().copy()
    with torch.no_grad():truth=pred(slice(0,64)).numpy()
    val=pn.output({k:v[:64]for k,v in data['y'].items()},cfg)
    cfg.update(check=abs(val-truth).max()/(1.+abs(truth).max()))
    assert cfg['check']<5.e-5
    return cfg
def check():
    from efficiency_plan import read_data,src,select
    import torch
    torch.set_num_threads(1)
    data=select(read_data(src(3,0,True)),2048)
    rec=pn.prepare(data,64,128,18)
    for mode in ('fm','force_clock/prior3'):
        a=fit(data,mode,131,steps=50)
        b=pn.fit(data,mode,131,steps=50)
        err=max(abs(a['w'+str(k)]-b['w'+str(k)]).max()for k in range(3))
        assert err<1.e-6
    for key in ('path','force_clock'):
        # Change the held-out labels in the fit data, withholding an equal set
        # of them unchanged for comparing evaluation. Check all non-mutated records.
        v=regression(data,key,9,rec)
        alt=np.arange(len(data['z']))%8==0
        x=dict(data)
        x[key]=np.where(alt,1.+3.*x[key],x[key])
        vv=regression(x,key,9,rec)
        assert abs(v-vv)[rec[-1]%8==4].max()==0.
        assert abs(v-vv)[rec[-1]%4==3].max()>1.e-7
        print(key,'M2',np.mean(v*v),flush=True)
if __name__=='__main__':check()
