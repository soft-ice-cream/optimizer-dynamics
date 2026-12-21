"""Neural posterior-mean calibration with a coupled, exactly centered loss.

Only the observed 12 channel contributions and the even context are needed
when applying a fitted student. The latent grid is training-only.
"""
from common import *
from period_store import dump,load
import torch
from torch import nn
from dataclasses import dataclass,replace,asdict
torch.set_num_threads(1)
@dataclass(frozen=True)
class Settings:
    method:str='ant'
    cv:str='fit'
    variant:str=''
    init:str='prior'
    n:int=2048
    pen:float=.1
    width:int=16
    steps:int=120
    batch:int=128
    lr:float=.003
    wd:float=.1
    cap:float=1.
    reg:float=.01

def subset(x,i):
    return {k:v[i]for k,v in x.items()}
def tensor(x,device='cpu'):
    return {k:torch.as_tensor(v,dtype=torch.float64,device=device)for k,v in x.items()}
def init(size,dim,sf,seed):
    rng=np.random.default_rng(seed)
    scale=np.sqrt(3./dim)
    return [rng.uniform(-scale,scale,size=(dim,sf.width)),rng.uniform(-.25,.25,(1,sf.width)),
       np.zeros((sf.width,size)),np.zeros((1,size))]
def neural(p,c,params,cap):
    w,r,u,b=params
    hidden=torch.tanh(c@w+r)
    gate=torch.tanh((hidden@u+b)/cap)*cap
    return torch.sum(gate*p,-1)
def tv(v):
    return torch.sum((v-v.mean(0))**2)/len(v)
def mean_center(z):
    return z-z.mean(0)
def coef(R,P,cfg):
    n,d,h=R.shape
    fitted=cfg.cv in ('fit','channel')
    if not fitted:
        v={'none':0.,'unit':1.,'half':.5}[cfg.cv]
        return torch.full((n,d),v,dtype=R.dtype,device=R.device)
    ans=torch.zeros(n,d,dtype=R.dtype,device=R.device)
    for i in (0,1):
        x=mean_center(R[i::2]);q=mean_center(P[i::2])
        dims=(0,2)if cfg.cv=='channel'else (0,1,2)
        den=(q*q).sum(dims)
        pen=cfg.reg*(den+.0001*n)
        val=((q*x).sum(dims)+pen)/(den+pen)
        ans[1-i::2]=val.clamp(-1.,1.)
    return ans
def data(d,b,cfg):
    pair=cfg.method=='ant'
    n=cfg.n//2 if pair else cfg.n
    if n>len(d['t']) or n%2:raise ValueError('Insufficient or odd sample count')
    d=subset(d,slice(n))
    t=d['t']
    one=torch.ones_like(t)
    cs=lambda x:torch.cat([one[:,None],x],1)
    pre=1. if cfg.init=='prior'else 0.
    def grad(p,c,r):return (p*r[:,None])[:,:,None]*cs(c)[:,None,:]
    def path(p,t):return pre*p.sum(1)-t/b
    p,c=d['p'],d['c']
    if pair:
        q,h=d['q'],d['h']
        l=path(p,t);a=path(q,-t)
        R=.5*(grad(p,c,l)+grad(q,h,a))
        inp=dict(p=p,c=c,q=q,h=h,l=l[:,None],a=a[:,None])
    else:
        if cfg.cv!='none':raise ValueError('Correction only applies to an antithetic pair.')
        v=t if cfg.method=='raw'else d[cfg.method]
        l=path(p,v)
        R=grad(p,c,l)
        inp=dict(p=p,c=c,l=l[:,None])
    if cfg.cv!='none':
        g,w,e,v=[d[k]for k in 'gwev']
        # Exact conditional labels in the surrogate. The observed covariates
        # are evaluated separately for each branch, including the prestage.
        y=(d['mp'+cfg.variant]-t)/b
        z=(d['ma'+cfg.variant]+t)/b
        U=.5*(grad(g,w,y)+grad(e,v,z))
        gain=coef(R,U,cfg)
        delta=R-U*gain[:,:,None]
        inp.update(g=g*gain*y[:,None],w=w,e=e*gain*z[:,None],v=v)
        a=gain.mean()
    else:delta=R;a=one.new_zeros(())
    return inp,torch.stack([tv(R),tv(delta),a])
def loss(v,weights,cfg):
    def term(p,c,l):
        r=neural(p,c,weights,cfg.cap)
        return (l.squeeze(-1)+.5*(1.+cfg.pen)*r)*r
    y=term(v['p'],v['c'],v['l'])
    if cfg.method=='ant':
        y=.5*(y+term(v['q'],v['h'],v['a']))
        if cfg.cv!='none':
            y-=.5*(neural(v['g'],v['w'],weights,cfg.cap)+neural(v['e'],v['v'],weights,cfg.cap))
    return y
def train_many(ds,b,cfg,seeds,dtype=torch.float32):
    if len(ds)!=len(seeds):raise ValueError
    dev=ds[0]['t'].device
    n=len(ds)
    states=[];stats=[];paths=[];idx=[]
    for d,s in zip(ds,seeds):
        inputs,r=data(d,b,cfg)
        states.append(init(inputs['p'].shape[-1],inputs['c'].shape[-1],cfg,s))
        stats.append(r);paths.append(inputs)
        size=len(inputs['p'])
        bs=cfg.batch//(2 if cfg.method=='ant' else 1)
        idx.append(np.random.default_rng(s+1).integers(0,size,(cfg.steps,bs)))
    ids=torch.as_tensor(np.stack(idx,axis=1)+np.arange(n)[None,:,None]*size,device=dev)
    names=list(inputs)
    splits=[inputs[x].shape[1]for x in names]
    z=torch.cat([torch.cat([d[k]for k in names],dim=1)for d in paths],dim=0).to(dtype)
    weights=[nn.Parameter(torch.as_tensor(np.stack(p),device=dev,dtype=dtype))for p in zip(*states)]
    opt=torch.optim.AdamW(weights,lr=cfg.lr,weight_decay=cfg.wd,foreach=True)
    rates=cfg.lr*(.03+.97*.5*(1.+np.cos(np.pi*np.arange(cfg.steps)/cfg.steps)))
    for j,u in enumerate(ids):
        batch=dict(zip(names,z[u].split(splits,-1)))
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=float(rates[j])
        val=loss(batch,weights,cfg).mean(-1)
        val.sum().backward()
        opt.step()
    out=[q.detach().double()for q in weights]
    if not all(torch.isfinite(q).all() for q in out):raise ArithmeticError('Nonfinite neural parameters')
    return out,torch.stack(stats)
def predict(v,p,c,params,b,cfg):
    w=v[p]
    return b*(neural(w,v[c],params,cfg.cap)+(w.sum(-1)if cfg.init=='prior'else 0.))
def evaluate(q,params,b,cfg):
    p=predict(q,'p','c',params,b,cfg)
    a=predict(q,'q','h',params,b,cfg)
    return p.clamp(-1.,1.),a.clamp(-1.,1.)
def numpy_model(W,u=0):
    return {f'w{j}':w[u].detach().cpu().numpy()for j,w in enumerate(W)}
def forward(p,c,coef,cap=1.,skip=True):
    a,r,u,b=[coef[f'w{j}']for j in range(4)]
    hidden=np.tanh(c@a+r)
    strength=cap*np.tanh((hidden@u+b)/cap)
    return np.sum((strength+float(skip))*p,axis=1)
