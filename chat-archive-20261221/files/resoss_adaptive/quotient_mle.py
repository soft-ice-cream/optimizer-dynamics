"""End-to-end marginal likelihood training with exact zero-mean controls.

A bounded map outputs a mean parameter b and lower-triangular R, defining
x | angle ~ N(R^{-T} b, (R R^T)^{-1}) in the normalized coordinates.
The centered correction has zero expectation at every fixed network,
including the derivative under the same integrability assumptions.
"""
from quotient_score import *
from dataclasses import dataclass,replace
from scipy.special import expit
@dataclass(frozen=True)
class MLE:
    n:int=8192
    steps:int=240
    width:int=48
    lr:float=.002
    penalty:float=.2
    wd:float=.1
    batch:int=192
    scale:float=.1
    shrink:float=1.
    adaptive:bool=False
    maxnorm:float=5.
    robust:float=0.
def tablemap():
    basis=np.zeros((10,4,4))
    basis[np.arange(4),np.arange(4),np.arange(4)]=1.
    basis[4+np.arange(6),TRI[1],TRI[0]]=1.
    return basis
def transform(v):
    b=1.5*np.tanh(v[:,:4]/1.5)
    dg=.55*np.tanh(v[:,4:8]/.55)
    R=(np.column_stack([np.exp(dg),.55*np.tanh(v[:,8:]/.55)])@tablemap().reshape(10,-1)).reshape(-1,4,4)
    inv=np.linalg.inv(R)
    C=inv.transpose(0,2,1)@inv
    m=mv(inv.transpose(0,2,1),b)
    return vector(m,C+outer(m,m)-np.eye(4))
def unscaled(a,w):
    h=standard(a['feature'],w)
    for j in range(3):
        h=h@w['w'+str(j)]+w['b'+str(j)]
        if j<2:h*=expit(h)
    return h*float(w['scale'])
def decision(a,w):
    return transform(unscaled(a,w)*float(w['shrink']))
def signal(x):
    return np.concatenate([x,x*x/np.sqrt(2.),x[...,TRI[0]]*x[...,TRI[1]]],axis=-1)
def targets(a,p,d,opts,n,adaptive=False):
    t=p['tng'][:n]
    P=projection(t)if d.nu>0. else np.broadcast_to(np.eye(4),(n,4,4))
    i=[];r=[]
    for name in opts:
        mode,key=(name.split('_',1) if '_' in name else ('base',name))
        if mode=='base':
            delta=np.zeros_like(a['raw'][:n])
        else:
            delta=a['raw'][:n]-a[key][:n]
        if mode=='project'and not adaptive:delta=project(delta,P)
        r.append(delta)
        if mode=='clock'and not adaptive:raise ValueError('clock control requires adaptive')
        i.append((mode in ('project','clock'))and d.nu>0. and adaptive)
    return np.stack(r),np.asarray(i)
def tensors(a,p,d,n,opts,device='cuda',adaptive=False,robust=0.,double=False):
    import torch
    add=lambda x:torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float64 if double else torch.float32,device=device)
    y=p['points'][:n]
    delta,mask=targets(a,p,d,opts,n,adaptive)
    q={}
    fr=standard(a['feature'][:n],q)
    # Construct quadratic features once; standardized second moments are
    # multiplied by matching natural parameters.
    mat=add(tablemap().reshape(10,-1))
    dual=tablemap()
    dual[:4]/=np.sqrt(2.)
    tri=add(dual.reshape(10,-1).T)
    lprior=p['logw'][:n]
    if robust>0.:
        y0=p['end'][:n]
        ref=np.log(6.)-2.*np.log(4.*np.pi)-4.*np.log1p(.25*inner(y0,y0))
        guard=np.log(robust/(1.-robust))+ref-p['logref'][:n]
    else:guard=np.full(n,-1.e6)
    geom=None
    if any(name.startswith('clock_')for name in opts):
        finite=add(np.array([name.startswith('clock_')for name in opts],float))[:,None,None,None]
        sp=p['speed'][:n]
        rho=np.sqrt(inner(sp,sp))
        unit=sp/np.maximum(1.e-20,rho)[:,None]
        geom=dict(t=add(unit),omega=add(rho*rho/(1.+rho*rho)),B=add(rho/(1.+rho*rho)),
                  phase=add(p['standard'][:n]),flag=finite)
    return q,dict(X=add(fr),T=add(signal(y)),lp=add(lprior),dir=add(p['tng'][:n]),delta=add(delta),geom=geom,
             mask=add(mask)[:,None,None,None],mat=mat,tri=tri,I=add(np.eye(4)),guard=add(guard))
def objective(v,g,ind,adaptive=False):
    import torch
    b=1.5*torch.tanh(v[...,:4]/1.5)
    dg=.55*torch.tanh(v[...,4:8]/.55)
    A=torch.cat([torch.exp(dg),.55*torch.tanh(v[...,8:]/.55)],-1)
    R=(A@g['mat']).reshape(*v.shape[:-1],4,4)
    P=R@R.transpose(-2,-1)
    eta=R@b.unsqueeze(-1)
    def natural(w,H):
        return torch.cat([w.squeeze(-1),-(H.flatten(-2)@g['tri'])],dim=-1)
    k=natural(eta,P-g['I'])
    z=(g['T'][ind].unsqueeze(0)@k.unsqueeze(-1)).squeeze(-1)
    ll=torch.logsumexp(g['lp'][ind].unsqueeze(0)+z,-1)+(dg-.5*b*b).sum(-1)
    guarded=torch.logaddexp(ll,g['guard'][ind].unsqueeze(0))
    if adaptive:
        t=g['dir'][ind][None,:,:,None]
        geom=g['geom']
        if geom is not None:
            f=geom['flag']
            t=t+f*(geom['t'][ind][None,:,:,None]-t)
            omega=1.+f*(geom['omega'][ind][None,:,None,None]-1.)
            B=f*geom['B'][ind][None,:,None,None]
        else:omega=1.
        h=P@t
        theta=(eta*t).sum(-2,keepdim=True)
        u=(t*h).sum(-2,keepdim=True)
        scale=(1.-omega)+omega*u
        w=eta-h*(omega*theta/scale)
        H=P-omega*(h@h.transpose(-2,-1))/scale-g['I']+omega*(t@t.transpose(-2,-1))
        if geom is not None:
            phase=geom['phase'][ind][None,:,None,None]
            # Cross terms of the retained random scalar w with the centered
            # thermal / bridge statistic. The last term uses Var(w)=1.
            d1=g['delta'][:,ind,:4].unsqueeze(-1)
            cross=(d1*(h/scale-t)).sum(-2,keepdim=True)
            extra=B*phase*(theta/scale-cross)-.5*B*B*(u-1.)/scale*(phase**2-1.)
            extra=extra.squeeze(-1).squeeze(-1)
        q=natural(w,H)
        k=k+g['mask'].squeeze(-1)*(q-k)
    control=(k*g['delta'][:,ind]).sum(-1)
    if adaptive and g['geom'] is not None:control=control+extra
    return -guarded+control
def train(a,p,d,cfg,opts,s,device='cuda'):
    import torch
    import torch.nn as nn
    torch.manual_seed(s)
    n=cfg.n
    info,g=tensors(a,p,d,n,opts,device,cfg.adaptive,cfg.robust)
    X=g['X'];count=len(opts)
    sizes=[X.shape[1],cfg.width,cfg.width,14]
    W=[];B=[]
    for j,(left,right)in enumerate(zip(sizes[:-1],sizes[1:])):
        u=torch.empty((1,left,right),device=device).uniform_(-np.sqrt(3./left),np.sqrt(3./left))
        if j==2:u.zero_()
        W.append(nn.Parameter(u.repeat(count,1,1)))
        B.append(nn.Parameter(torch.zeros((count,1,right),device=device)))
    scale=cfg.scale
    params=W+B
    opt=torch.optim.AdamW(params,lr=cfg.lr,weight_decay=cfg.wd,foreach=True)
    def pred(idx):
        h=X[idx][None].expand(count,-1,-1)
        for j in range(3):
            h=torch.bmm(h,W[j])+B[j]
            if j<2:h=torch.nn.functional.silu(h)
        return h*scale
    ids=np.random.default_rng(s+1).integers(n,size=(cfg.steps,cfg.batch))
    rate=cfg.lr*(.08+.92*.5*(1.+np.cos(np.arange(cfg.steps)*np.pi/cfg.steps)))
    for j,i in enumerate(torch.as_tensor(ids,device=device)):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=float(rate[j])
        v=pred(i)
        loss=objective(v,g,i,cfg.adaptive)
        if cfg.penalty:loss=loss+.5*cfg.penalty*(v*v).sum(-1)
        loss.mean(1).sum().backward()
        if cfg.maxnorm:
            val=sum((u.grad*u.grad).sum((1,2))for u in params)
            f=(cfg.maxnorm/torch.sqrt(val+1.e-15)).clamp(max=1.)[:,None,None]
            for u in params:u.grad.mul_(f)
        opt.step()
    with torch.no_grad():sample=pred(slice(256)).cpu().numpy()
    state={}
    for j in range(3):
        state[f'w{j}']=W[j].detach().cpu().numpy().copy()
        state[f'b{j}']=B[j].detach().cpu().numpy().copy()
    out={}
    for j,key in enumerate(opts):
        w=dict(info,scale=scale,shrink=cfg.shrink,seed=s,steps=cfg.steps,penalty=cfg.penalty,
               adaptive=int(cfg.adaptive),n=cfg.n,distinct=len(np.unique(ids)),method=key,
               **{k:u[j]for k,u in state.items()})
        err=abs(sample[j]-unscaled(dict(feature=a['feature'][:256]),w)).max()
        if not err<.0002:raise ArithmeticError((key,err))
        w['export']=err;out[key]=w
    return out
def check(device='cuda'):
    import torch
    torch.set_num_threads(1)
    rows=[]
    for m,i in ((2,2),(3,6),(3,8)):
        a=load(file(m,i))['train'];d=design(m,i)
        p=load(cache(m,i));n=64
        opts=['plain','project_full','along_microphase','project_microphase']
        r=np.random.default_rng(3695000000+100*m+i)
        for adaptive in (False,True):
            _,g=tensors(a,p,d,n,opts,device,adaptive,0.,True)
            x=r.normal(size=(len(opts),n,14))*.12
            v=torch.tensor(x,device=device,requires_grad=True)
            h=torch.tensor(r.normal(size=x.shape),device=device)
            fn=lambda u:objective(u,g,slice(None),adaptive)
            f=fn(v)
            grad=torch.autograd.grad(f.sum(),v)[0]
            eps=1.e-5
            finite=((fn(v+eps*h)-fn(v-eps*h))/(2.*eps)-(grad*h).sum(-1)).abs().max().item()
            # An independent direct evaluation for each sampled covariance.
            j=0
            u,C=invert(transform(x[j]))
            C=C+np.eye(4)-outer(u,u)
            z=p['points'][:n].astype(float)-u[:,None,:]
            A=np.linalg.inv(C)
            ll=-.5*np.einsum('nij,njk,nik->ni',z,A,z)-.5*np.linalg.slogdet(C)[1][:,None]
            ll+=.5*inner(p['points'][:n].astype(float),p['points'][:n].astype(float))
            direct=logsumexp(p['logw'][:n]+ll,axis=1)
            err=abs(direct+f[j].detach().cpu().numpy()).max()
            # At zero, covariances are the identity. The derivative must be
            # the independently assembled projected score on this stencil.
            a0=torch.zeros_like(v,requires_grad=True)
            deriv=torch.autograd.grad(-fn(a0).sum(),a0)[0].cpu().numpy()
            T=g['T'].cpu().numpy();w=g['lp'].softmax(1).cpu().numpy()
            score=np.einsum('ni,nij->nj',w,T)
            score[:,4:8]-=1./np.sqrt(2.)
            delta=targets(a,p,d,opts,n,False)[0]
            true=score[None]-delta
            true[:,:,4:8]*=-np.sqrt(2.)
            true[:,:,8:]*=-1.
            match=abs(true-deriv).max()
            row=dict(m=m,i=i,adaptive=int(adaptive),derivative=finite,gaussian=err,score=match)
            rows.append(row);print(row,flush=True)
            assert finite<1.e-5 and err<2.e-5 and match<2.e-6
        out=train(a,p,d,MLE(n=2048,steps=12),opts,3695300000+i,device)
        assert all(np.isfinite(decision(a,w)).all()for w in out.values())
    save('quotient_mle_check',rows)
OPTS=['plain','project_microphase','project_full','project_micro','along_microphase','along_full']
def mlefile(m,i):return ROOT/'quotient_cache'/f'mle_{m}_{i}.npz'
def dev(first=0,last=100):
    import torch
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(),flush=True)
    tic=time.perf_counter()
    for m,i in protocols()[first:last]:
        if mlefile(m,i).exists():continue
        a=load(file(m,i))['train'];p=load(cache(m,i))
        d=design(m,i)
        models={}
        for k,c in [('A',MLE()),('B',MLE(steps=80,penalty=1.)),('C',MLE(steps=300,adaptive=True))]:
            w=train(a,p,d,c,OPTS,init(m,i)+45990)
            models.update({f'{k}_{name}':x for name,x in w.items()})
        dump(mlefile(m,i),models)
        print(m,i,round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':
    if sys.argv[1:]and sys.argv[1]=='check':check(*sys.argv[2:])
    else:dev(*map(int,sys.argv[1:]))
