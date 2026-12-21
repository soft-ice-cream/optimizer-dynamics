"""Tune the complete-data upper bound and marginal MLE on secondary samples."""
from phasepilot_data import *
from quotient_finite import finite
from phaseop_likelihood import natural as natural4
from scipy.special import logsumexp

NAMES=['plain','along_microphase','clock_microphase','clock_micro','clock_full']
GAMMA=[.05,.2,1.,4.,16.]
CHECKPOINTS=[60,150,300]
SHRINK=[.4,.75,1.]
def names():
    return [(name,penalty)for name in NAMES for penalty in GAMMA]
def key(n,k,j,penalty,shrink):
    return f'{n}_{k}_{j}_{penalty:g}_{shrink:g}'
def obj_em(v,g,index,penalty):
    import torch
    b=1.5*torch.tanh(v[...,:4]/1.5)
    eta=.55*torch.tanh(v[...,4:8]/.55)
    A=torch.cat((torch.exp(eta),.55*torch.tanh(v[...,8:]/.55)),axis=-1)
    R=(A@g['mat']).reshape(*v.shape[:-1],4,4)
    H=R@R.transpose(-2,-1)-g['I']
    x=(R@b.unsqueeze(-1)).squeeze(-1)
    t=torch.cat([x,-H.flatten(-2)@g['tri']],-1)
    ll=(t*g['moment'][:,index]).sum(-1)+(eta-.5*b*b).sum(-1)-.5*H.diagonal(dim1=-1,dim2=-2).sum(-1)
    return -ll+.5*penalty*(v*v).sum(-1)
def score_label(a,p,key,n):
    q=p['score'][:n]
    if key=='plain':return q
    name,k=key.split('_',1)
    delta=a['raw'][:n]-a[k][:n]
    if name=='along':return q-delta
    return q-finite(delta,p['speed'][:n],p['standard'][:n])
def prep_em(a,p,opts,n,device,dtype=None):
    import torch
    if dtype is None:dtype=torch.float32
    def to(v):return torch.as_tensor(np.ascontiguousarray(v),dtype=dtype,device=device)
    c={}
    X=standard(a['feature'][:n],c)
    dual=tablemap()
    dual[:4]/=np.sqrt(2.)
    vals={k:score_label(a,p,k,n)for k in dict.fromkeys(opts)}
    return c,dict(X=to(X),moment=to(np.stack([vals[k]for k in opts])),I=to(np.eye(4)),
        mat=to(tablemap().reshape(10,-1)),tri=to(dual.reshape(10,-1).T))
def train_grid(a,p,d,cfg,cases,s,em=False,device='cuda',steps=CHECKPOINTS,use_geometry=True):
    import torch
    from torch import nn
    torch.manual_seed(s)
    opts=[k for k,u in cases];count=len(opts)
    reg=torch.as_tensor([u for k,u in cases],device=device,dtype=torch.float32)[:,None]
    if em:
        info,g=prep_em(a,p,opts,cfg.n,device)
    else:
        info,g=tensors(a,p,d,cfg.n,opts,device,use_geometry)
    X=g['X'];sizes=[X.shape[-1],cfg.width,cfg.width,14]
    W=[];B=[]
    for j,(a0,b) in enumerate(zip(sizes,sizes[1:])):
        u=torch.empty((1,a0,b),device=device).uniform_(-np.sqrt(3./a0),np.sqrt(3./a0))
        if j==2:u.zero_()
        W.append(nn.Parameter(u.repeat(count,1,1)))
        B.append(nn.Parameter(torch.zeros((count,1,b),device=device)))
    params=W+B
    opt=torch.optim.AdamW(params,lr=cfg.lr,weight_decay=cfg.wd,foreach=True)
    def pred(idx):
        v=X[idx][None].expand(count,-1,-1)
        for j in range(3):
            v=torch.bmm(v,W[j])+B[j]
            if j<2:v=torch.nn.functional.silu(v)
        return v*cfg.scale
    ids=np.random.default_rng(s+1).integers(cfg.n,size=(cfg.steps,cfg.batch))
    rate=cfg.lr*(.08+.92*.5*(1.+np.cos(np.arange(cfg.steps)*np.pi/cfg.steps)))
    for j,i in enumerate(torch.as_tensor(ids,device=device)):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=float(rate[j])
        v=pred(i)
        if em:loss=obj_em(v,g,i,reg)
        else:loss=objective(v,g,i,use_geometry)+.5*reg*(v*v).sum(-1)
        loss.mean(1).sum().backward()
        if cfg.maxnorm:
            val=sum((u.grad*u.grad).sum((1,2))for u in params)
            f=(cfg.maxnorm/torch.sqrt(val+1.e-15)).clamp(max=1.)[:,None,None]
            for u in params:u.grad.mul_(f)
        opt.step()
        if j+1 in steps:
            with torch.no_grad():sample=pred(slice(256)).cpu().numpy()
            state={}
            for l in range(3):
                state[f'w{l}']=W[l].detach().cpu().numpy().copy()
                state[f'b{l}']=B[l].detach().cpu().numpy().copy()
            group=[]
            for l,(name,pen) in enumerate(cases):
                m=dict(info,scale=cfg.scale,shrink=1.,seed=s,steps=j+1,penalty=pen,
                    adaptive=int(not em),n=cfg.n,distinct=len(np.unique(ids[:j+1])),
                    method=name,**{k:u[l]for k,u in state.items()})
                err=abs(sample[l]-unscaled(dict(feature=a['feature'][:256]),m)).max()
                if err>.0002:raise ArithmeticError((name,err))
                m['export']=err
                group.append(m)
            yield j+1,group

def score_batch(b,base,maps,device='cuda',chunk=128):
    """Stencil validation with a full reference Gaussian as a control."""
    import torch
    cast=lambda v:torch.as_tensor(np.ascontiguousarray(v),device=device,dtype=torch.float32)
    out=[]
    v=maps.reshape(-1,14)
    u,D=invert(v)
    C=np.eye(4)+D-outer(u,u)
    F=natural4(u,C).reshape(*maps.shape[:-1],15)
    F[:,:,5:9]+=.5
    for j in range(0,len(b['feature']),chunk):
        h=slice(j,j+chunk)
        T=cast(signal(b['points'][h]))
        c=cast(F[h])
        c[:,:,5:9]*=np.sqrt(2.)
        w=cast(b['logw'][h]);H=w[:,:,None]+T@c[:,:,1:].transpose(-2,-1)
        z=torch.logsumexp(H,dim=1)-torch.logsumexp(w,dim=1)[:,None]+c[:,:,0]
        out.append(z.cpu().numpy().astype(float))
    raw=np.concatenate(out)
    f=b['logref'][:,None]
    u=b['end'][:,None,:]
    safe=guarded((f+raw)[:,None,:],u)[:,0,:]-guarded(f[:,None,:],u)[:,0,:]
    return safe,raw
def tune(k,r,n,a,p,b,device='cuda'):
    path=ROOT/f'phasepilot_val_{k}_{r}_{n}.csv'
    if path.exists():return
    d=DESIGNS[k];s=seed(k,r)
    cfg=choose_cfg(n)
    rows=[];baseline=load(params(k,r))
    for em in (False,True):
        for j,state in train_grid(a,p,d,cfg,names(),s+30000,em,device):
            v=[];tags=[]
            for m in state:
                a0=unscaled(b,m)
                if not em and m['penalty']==.2 and j==300:
                    d0=abs(a0-unscaled(b,baseline[f"{n}_{m['method']}"])).max()
                    assert d0<.001,(d0,k,r,m['method'])
                for shrink in SHRINK:
                    v.append(transform(a0*shrink))
                    tags.append((m,shrink))
            safe,raw=score_batch(b,None,np.stack(v,axis=1),device)
            for i,(m,shrink)in enumerate(tags):
                rows.append(dict(group=k,r=r,n=n,method=m['method'],em=int(em),steps=j,penalty=m['penalty'],
                      shrink=shrink,gain=safe[:,i].mean(),raw=raw[:,i].mean(),
                      se=safe[:,i].std(ddof=1)/np.sqrt(len(raw)),mass=b['discard'].max(),export=m['export']))
    save(path.stem,rows)
def run(groups='ABCDGH',reps=6,device='cuda'):
    import torch
    torch.set_num_threads(1)
    tic=time.perf_counter()
    print(torch.cuda.get_device_name()if device=='cuda'else device,flush=True)
    for r in range(reps):
        for k in groups:
            v=load(dataset(k,r));b=load(vfile(k,r))
            for n in BUDGET:
                tune(k,r,n,v['a'],v['p'],b,device)
                print(k,r,n,round(time.perf_counter()-tic,2),flush=True)
def check(device='cpu'):
    import torch
    torch.set_num_threads(1)
    rows=[]
    for k in 'AGH':
        v=load(dataset(k,0));b=load(vfile(k,0))
        q=v['a'];p=v['p'];n=128;d=DESIGNS[k]
        opts=NAMES
        c,g=prep_em(q,p,opts,n,device,torch.float64)
        rng=np.random.default_rng(valseed(k,0)+2000)
        X=rng.normal(size=(len(opts),n,14))*.1
        z=torch.tensor(X,device=device,requires_grad=True)
        loss=obj_em(z,g,slice(None),0.)
        x0=torch.zeros_like(z,requires_grad=True)
        a=torch.autograd.grad(-obj_em(x0,g,slice(None),0.).sum(),x0)[0].cpu().numpy()
        y=g['moment'].cpu().numpy().copy()
        y[:,:,4:8]*=-np.sqrt(2.)
        y[:,:,8:]*=-1.
        err=abs(a-y).max()
        _,h=tensors(q,p,d,n,['plain'],device,True,0.,True)
        raw=objective(z[:1],h,slice(None),True)[0]
        gap=(loss[0]-raw).detach().cpu().numpy()
        pred=transform(X[0])
        u,A=invert(pred)
        cov=np.eye(4)+A-outer(u,u)
        prec=np.linalg.inv(cov)
        fx=mv(prec,u)
        logpart=.5*(np.linalg.slogdet(cov)[1]+inner(fx,u))+.5*np.trace(prec-np.eye(4),axis1=-2,axis2=-1)
        exact=logpart-inner(vector(fx,-prec+np.eye(4)),g['moment'][0].cpu().numpy())
        diff=abs(loss[0].detach().cpu().numpy()-exact).max()
        b0={k:v[:n]for k,v in b.items()if k!='seed'}
        safe,baseline=score_batch(b0,None,pred[:,None,:],device)
        x=b0['points'].astype(float)
        h=x-u[:,None,:]
        logmix=logsumexp(b0['logw']+.5*inner(x,x)-.5*inner(h@prec,h),axis=1)
        logmix-=.5*np.linalg.slogdet(cov)[1]+logsumexp(b0['logw'].astype(float),axis=1)
        ev=abs(logmix-baseline[:,0]).max()
        row=dict(group=k,slope=err,direct=diff,eval=ev,min_gap=gap.min())
        print(row,flush=True);rows.append(row)
        assert max(err,diff)<1.e-9 and ev<3.e-4 and gap.min()>-1.e-4
    save('phasepilot_check',rows)
if __name__=='__main__':
    if sys.argv[1:]and sys.argv[1]=='check':check(*sys.argv[2:])
    elif len(sys.argv)>2:run(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
    else:run()
