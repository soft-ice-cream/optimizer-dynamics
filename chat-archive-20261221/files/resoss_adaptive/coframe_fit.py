"""Small networks and ridge alternatives for the co-rotating operator."""
from coframe_score import *
from scipy.special import expit
from dataclasses import dataclass,replace
def phase(z):return z/np.maximum(abs(z),1.e-12)
def visible(a,d,kind='full'):
    z=a['z'];t=a['t'];v=a['last']
    x,y=phase(z).T
    u,w=phase(v).T
    p=y*x.conj()**d.m
    q=w*u.conj()**d.m
    t1,t2=t.T
    slow=np.column_stack([abs(z),abs(v),t1*t2,t*t])
    def split(*z):
        v=np.column_stack(z)
        return np.column_stack([v.real,v.imag])
    r=split(p*t1,p*t2,q*t1,q*t2,p**2,q**2,u*x.conj(),w*y.conj())
    A=x**2
    car=split(*[A**k for k in range(1,d.m+1)],y*y)
    if kind=='state':return np.column_stack([stack(z),t])
    if kind=='slow':return np.column_stack([slow,r])
    out=[slow,r,car]
    if kind=='full':out.extend([a['side']])
    if kind=='poly':
        U=np.column_stack([slow,r])
        out.extend([np.einsum('ij,ik->ijk',U,car).reshape(len(x),-1)])
    return np.column_stack(out)
def standard(x,k):
    if 'avg'not in k:
        k.update(avg=x.mean(0),std=np.maximum(x.std(0),1.e-7))
    return np.clip((x-k['avg'])/k['std'],-7.,7.)
def prior(a,p):
    return a[p]if p else np.zeros((len(a['t']),14))
def ridge(X,Y,alpha):
    h=np.column_stack([np.ones(len(X)),X])
    reg=np.full(h.shape[1],alpha*len(X));reg[0]*=.05
    return np.linalg.solve(h.T@h+np.diag(reg),h.T@Y)
def predict_ridge(X,w):
    return w[0]+X@w[1:]
def simple(a,b,d,sizes=(2048,8192)):
    res=[]
    for n in sizes:
        y=a['side'][:n]
        for kind in ('slow','plain','full','poly','state'):
            k={}
            x=standard(visible(a,d,kind)[:n],k)
            h=standard(visible(b,d,kind),k)
            keys=['harm','res','raw','anti_harm','anti_res','micro','lab','start']
            p=np.concatenate([a[name][:n]-y for name in keys],axis=1)
            for alpha in (.01,.1,.5,2.,10.):
                w=ridge(x,p,alpha)
                scores=predict_ridge(h,w).reshape(len(h),len(keys),14)
                tv=b['harm']-b['side']
                for j,name in enumerate(keys):
                    pred=scores[:,j]
                    val=inner(pred,2.*tv-pred)
                    scale=inner(pred,tv).mean()/max(1.e-30,inner(pred,pred).mean())
                    res.append(dict(n=n,kind=kind,method=name,alpha=alpha,improve=val.mean(),
                         opt=scale,oracle=max(0.,scale)**2*inner(pred,pred).mean()))
    return res

@dataclass(frozen=True)
class Config:
    n:int=2048
    width:int=48
    steps:int=320
    batch:int=256
    rate:float=.003
    wd:float=.05
    kind:str='full'
    prior:str='side'
    shrink:float=1.
    maxnorm:float=5.
    l2:float=0.
    cap:float=0.
    scale:float=0.
    depth:int=2
def evaluate(x,w):
    out=standard(x,w)
    for k in range(int(w['depth'])+1):
        out=out@w[f'w{k}']+w[f'b{k}']
        if k<int(w['depth']):out*=expit(out)
    if float(w['cap']):out=float(w['cap'])*np.tanh(out/float(w['cap']))
    return out*w['scale']*float(w['shrink'])
def decorate(x,w,ids):
    return standard(x[ids],w)
def batchfit(x,y,cfg,seed,device='cuda'):
    """Same initialization and minibatch order, separate networks per target.
    x common [n,p], y [b,n,14]. y is already prior-subtracted.
    """
    import torch
    from torch import nn
    torch.manual_seed(seed)
    opts=dict(depth=cfg.depth,shrink=cfg.shrink,cap=cfg.cap)
    x=standard(x[:cfg.n],opts)
    if y.ndim!=3 or y.shape[1]!=len(x)or len(x)!=cfg.n:raise ValueError
    n=len(y)
    to=lambda t:torch.as_tensor(np.ascontiguousarray(t),dtype=torch.float32,device=device)
    inp=to(x)
    scale=np.full((n,1,1),cfg.scale) if cfg.scale>0. else np.maximum(1.e-6,np.sqrt(np.mean(y*y,axis=(1,2),keepdims=True)))
    lab=to(y/scale)
    sizes=[x.shape[-1]]+[cfg.width]*cfg.depth+[y.shape[-1]]
    mat=[];bias=[]
    for i,(a,b)in enumerate(zip(sizes[:-1],sizes[1:])):
        w=torch.empty((1,a,b),device=device).uniform_(-np.sqrt(3./a),np.sqrt(3./a))
        if i==cfg.depth:w.zero_()
        mat.append(nn.Parameter(w.expand(n,-1,-1).contiguous()))
        bias.append(nn.Parameter(torch.zeros((n,1,b),device=device)))
    params=mat+bias
    opt=torch.optim.AdamW(params,lr=cfg.rate,weight_decay=cfg.wd,foreach=True)
    def pred(h):
        h=h[None].expand(n,-1,-1)
        for i in range(cfg.depth+1):
            h=torch.bmm(h,mat[i])+bias[i]
            if i<cfg.depth:h=torch.nn.functional.silu(h)
        return cfg.cap*torch.tanh(h/cfg.cap) if cfg.cap else h
    rng=np.random.default_rng(seed+1)
    ids=rng.integers(cfg.n,size=(cfg.steps,cfg.batch))
    rate=cfg.rate*(.08+.92*.5*(1.+np.cos(np.arange(cfg.steps)*np.pi/cfg.steps)))
    for j,i in enumerate(torch.as_tensor(ids,device=device)):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=float(rate[j])
        z=pred(inp[i])
        err=(z-lab[:,i])**2
        if cfg.l2:err=err+cfg.l2*z*z
        err.mean((1,2)).sum().backward()
        if cfg.maxnorm:
            e=sum((p.grad**2).sum((1,2))for p in params)
            f=(cfg.maxnorm/torch.sqrt(e+1.e-15)).clamp(max=1.)[:,None,None]
            for p in params:p.grad.mul_(f)
        opt.step()
    with torch.no_grad():
        val=pred(inp[:256]).cpu().numpy()
    weights={}
    for k in range(cfg.depth+1):
        weights[f'w{k}']=mat[k].detach().cpu().numpy().copy()
        weights[f'b{k}']=bias[k].detach().cpu().numpy().copy()
    out=[]
    for j in range(n):
        w=dict(opts,scale=scale[j,0,0],**{k:p[j]for k,p in weights.items()})
        raw=x[:256]*w['std']+w['avg']
        err=abs(evaluate(raw,w)-val[j]*scale[j]*cfg.shrink).max()
        if not err<.0001*max(1.,scale[j,0,0]):raise ArithmeticError(('export',err))
        w.update(export=err,seed=seed,distinct=len(np.unique(ids)))
        out.append(w)
    return out
def fit(a,d,names,cfg,s,device='cuda'):
    X=visible(a,d,cfg.kind)
    base=prior(a,cfg.prior)
    y=np.stack([a[k][:cfg.n]-base[:cfg.n]for k in names])
    return {k:dict(w,kind=cfg.kind,prior=cfg.prior,method=k)for k,w in zip(names,batchfit(X,y,cfg,s,device))}
def predict_nn(b,d,w):
    return prior(b,str(w['prior']))+evaluate(visible(b,d,str(w['kind'])),w)
def nets(a,b,d,s,n=8192):
    out=[]
    names=['raw','res','harm','lab','micro','anti_harm','anti_res','start']
    for kind,steps in (('full',80),('plain',300),('full',300),('full',900),('slow',300)):
        cfg=Config(n=n,kind=kind,steps=steps)
        weights=fit(a,d,names,cfg,s)
        for k,w in weights.items():
            v=predict_nn(b,d,w)
            scores=risk(v,b)
            bonus=v-b['side']
            opt=inner(bonus,b['harm']-b['side']).mean()/max(1.e-30,inner(bonus,bonus).mean())
            out.append(dict(n=n,kind=kind,steps=steps,method=k,export=w['export'],opt=opt,**{l:q.mean()for l,q in scores.items()}))
    return out
def dev(run='simple'):
    if run=='nets':
        import torch
        print(torch.cuda.get_device_name(),flush=True)
        torch.set_num_threads(1)
    rows=[];start=time.perf_counter()
    for i in (0,1,9,2,3,4,5,6,7,8):
        for m in (2,3,1):
            if not file(m,i).exists():continue
            q=load(file(m,i));a=q['train'];b=q['test']
            d=design(m,i)
            res=simple(a,b,d)if run=='simple'else nets(a,b,d,init(m,i)+27000)
            rows.extend(dict(m=m,i=i,**r)for r in res)
            save('coframe_fit_'+run,rows)
            base=risk(b['side'],b)
            print(m,i,round(time.perf_counter()-start,2),base['loss'].mean(),max(u['improve']for u in res if u['method']=='harm'),flush=True)
if __name__=='__main__':dev(*sys.argv[1:])
