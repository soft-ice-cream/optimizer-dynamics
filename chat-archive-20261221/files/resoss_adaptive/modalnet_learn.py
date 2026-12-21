"""An unbiased first-order control for the gradient of a nonlinear readout.

All neural estimators consume only observed channels and context at inference.
The four multipliers share a tanh hidden layer. Their initial residuals vanish.
"""
from modalnet_features import *
from dataclasses import dataclass

@dataclass(frozen=True)
class Fit:
    method:str='path'
    cv:str='fit'
    pen:float=.10
    width:int=16
    steps:int=144
    batch:int=128
    lr:float=.004
    wd:float=.04
    cap:float=1.5
    bound:str='off'
    sample:int=2048

def index_rows(d,indices):
    return {k:v[indices]for k,v in d.items()}
def splitmix(v,slope,regular=.01):
    # A single strength for each of the two independent centered controls.
    R,P=v
    n=len(R)
    if n%2:raise ValueError('Equal folds required')
    H=R.flatten(1)
    U=P.flatten(2)
    out=torch.empty((n,2),dtype=U.dtype,device=U.device)
    for i in range(2):
        x=H[i::2];q=U[i::2]
        x=x-x.mean(0);q=q-q.mean(0)
        g=torch.einsum('nik,njk->ij',q,q)/len(x)
        c=torch.einsum('nik,nk->i',q,x)/len(x)
        r=regular*(g.diagonal()+1.e-6*slope)
        a=torch.linalg.solve(g+torch.diag(r),c+r)
        out[1-i::2]=a.clamp(-1.,1.)
    return out
def mapper(p,b,bound):
    if bound=='off':
        return p,torch.ones_like(p),torch.zeros_like(p)
    if bound=='tanh':
        z=torch.tanh(p*b)
        w=1.-z*z
        return z/b,w,-2.*b*z*w
    raise ValueError(bound)
def prep(data,b,cfg):
    """Package the neural objective as a list of per-path arrays.
    Use a leading sample index, sharing real data between competing fits.
    """
    n=cfg.sample
    anti=cfg.method=='ant'
    if anti:n//=2
    d=index_rows(data,slice(n))
    if len(d['t'])!=n or n%2 or cfg.method not in ('ant','path','raw','rb'):raise ValueError(cfg)
    one=torch.ones_like(d['t'])[:,None]
    null=one*0.
    q=.5*AMP*(1.-d['t']**2)[:,None]
    p,c,z=d['p'],d['c'],d['z']
    a,h=d['a'],d['h']
    def pack(what):
        return torch.cat([one,what],1)
    f=pack(c);u=pack(z)
    g,g1,g2=mapper(p.sum(1,keepdim=True),b,cfg.bound)
    pre=g*g1*p
    at=q if cfg.method=='path'else null
    if cfg.method=='path':
        speed=d['dp'].sum(1,keepdim=True)
        R=((pre-q*(g1*d['dp']+g2*p*speed))[:,:,None]*f[:,None,:]
            -q[:,:,None]*(g1*p)[:,:,None]*torch.cat([null,d['dc']],1)[:,None,:])
        w=1.5*(1.-d['t'].square())-1.
    elif anti:
        y=d['t'][:,None]/b
        l,l1,_=mapper(a.sum(1,keepdim=True),b,cfg.bound)
        R=.5*(((g-y)*g1*p)[:,:,None]*f[:,None,:]+((l+y)*l1*a)[:,:,None]*pack(h)[:,None,:])
        w=3.*d['t'].square()-1.
    else:
        y=d['t' if cfg.method=='raw'else 'rb'][:,None]/b
        R=((g-y)*g1*p)[:,:,None]*f[:,None,:]
        w=null[:,0]
    controls=torch.stack([d['P'],-w[:,None]*d['I']],dim=1)
    P=controls[:,:,:,None]*u[:,None,None,:]
    if cfg.cv=='fit':
        alpha=splitmix((R,P),1.)
    elif cfg.cv=='unit':alpha=one.repeat(1,2)
    elif cfg.cv=='none':alpha=null.repeat(1,2)
    else:raise KeyError(cfg.cv)
    if cfg.method in ('raw','rb')and cfg.cv!='none':raise ValueError('No score control specified for hard and RB')
    field=(controls*alpha[:,:,None]).sum(1)
    delta=R-(P*alpha[:,:,None,None]).sum(1)
    tr=lambda r:(r-r.mean(0)).square().flatten(1).sum(1).mean()
    stats=torch.stack([tr(R),tr(delta),*alpha.mean(0)])
    lab=d['rb'] if cfg.method=='rb'else d['t']
    return dict(p=p,c=c,a=a,h=h,z=z,U=field,l=lab[:,None]/b,r=at,dp=d['dp'],dc=d['dc']),stats

def param_init(cfg,dim,seed,device,dtype):
    gen=np.random.default_rng(seed)
    w=cfg.width
    scale=np.sqrt(3./dim)
    a=gen.uniform(-scale,scale,size=(dim,w))
    b=gen.uniform(-.25,.25,size=(1,w))
    return tuple(torch.as_tensor(x,dtype=dtype,device=device)for x in [a,b,np.zeros((w,4)),np.zeros((1,4))])
def act(x,cfg):
    return torch.tanh(x/cfg.cap)*cfg.cap
def model(C,W,cfg,D=None):
    w,b,t,h=W
    a=torch.tanh(C@w+b)
    f=act(a@t+h,cfg)
    if D is None:return f
    df=(((1.-a*a)*(D@w))@t)*(1.-(f/cfg.cap)**2)
    return f,df
def value(p,c,W,b,cfg):
    r=model(c,W,cfg)
    return mapper((p*(1.+r)).sum(-1),b,cfg.bound)[0]
def incremental(p,c,W,b,cfg,D=None):
    if D is not None:
        dp,dc=D
        r,dr=model(c,W,cfg,dc)
    else:r=model(c,W,cfg)
    z=p.sum(-1)
    delta=(p*r).sum(-1)
    g,m,_=mapper(z+delta,b,cfg.bound)
    old,o,_=mapper(z,b,cfg.bound)
    u=g-old if cfg.bound!='off' else delta
    if D is None:return old,u
    diff=(dp*r+p*dr).sum(-1)
    return old,u,m*diff+(m-o)*dp.sum(-1)
def objective(d,W,b,cfg):
    y=d['l'].squeeze(-1)
    def eq(old,u,y):
        return (old-y+.5*(1.+cfg.pen)*u)*u
    if cfg.method=='path':
        v,u,s=incremental(d['p'],d['c'],W,b,cfg,(d['dp'],d['dc']))
        loss=eq(v,u,0.)-d['r'].squeeze(-1)*s
    else:
        first=eq(*incremental(d['p'],d['c'],W,b,cfg),y)
        if cfg.method=='ant':
            second=eq(*incremental(d['a'],d['h'],W,b,cfg),-y)
            loss=.5*(first+second)
        else:loss=first
    if cfg.cv!='none':loss=loss-(model(d['z'],W,cfg)*d['U']).sum(-1)
    return loss

def train_many(inputs,b,cfg,seeds,dtype=torch.float32):
    if len(inputs)!=len(seeds):raise ValueError('Batch dimensions')
    xs=[];metrics=[];pars=[];indices=[]
    device=inputs[0]['c'].device
    for info,seed in zip(inputs,seeds):
        d,r=prep(info,b,cfg)
        xs.append(d);metrics.append(r)
        pars.append(param_init(cfg,d['c'].shape[1],seed,device,dtype))
        bs=cfg.batch//(2 if cfg.method=='ant' else 1)
        indices.append(np.random.default_rng(seed+1).integers(0,len(d['c']),(cfg.steps,bs)))
    nf=len(xs)
    size=len(xs[0]['p'])
    ids=np.stack(indices,axis=1)+np.arange(nf)[None,:,None]*size
    ids=torch.as_tensor(ids,device=device,dtype=torch.long)
    use=['p','c','l']
    if cfg.method=='path':use.extend(['dp','dc','r'])
    if cfg.method=='ant':use.extend(['a','h'])
    if cfg.cv!='none':use.extend(['U','z'])
    values=torch.cat([torch.cat([x[k]for x in xs])for k in use],dim=1).to(dtype)
    splits=[xs[0][k].shape[1]for k in use]
    W=[nn.Parameter(torch.stack(q))for q in zip(*pars)]
    opt=torch.optim.AdamW(W,lr=cfg.lr,weight_decay=cfg.wd,foreach=True)
    rates=cfg.lr*(.03+.97*.5*(1.+np.cos(np.pi*np.arange(cfg.steps)/cfg.steps)))
    for i,idx in enumerate(ids):
        x=dict(zip(use,values[idx].split(splits,dim=-1)))
        opt.param_groups[0]['lr']=float(rates[i])
        opt.zero_grad(set_to_none=True)
        loss=objective(x,W,b,cfg).mean(-1)
        loss.sum().backward()
        opt.step()
    out=[w.detach().to(REAL)for w in W]
    if not all(torch.isfinite(w).all() for w in out):raise ArithmeticError('Nonfinite fit')
    return out,torch.stack(metrics)
def evaluate_many(W,v,b,cfg,clip=True):
    y=v['t']
    p=b*value(v['p'],v['c'],W,b,cfg)
    a=b*value(v['a'],v['h'],W,b,cfg)
    if clip:
        p=p.clamp(-1.,1.);a=a.clamp(-1.,1.)
    return y*(p-a)-.5*(p*p+a*a)
