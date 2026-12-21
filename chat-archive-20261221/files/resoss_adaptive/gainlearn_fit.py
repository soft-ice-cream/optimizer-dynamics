"""Low-rank, shared calibration network on a two-gain local working density."""
from common import *
from duo_moments import grid,poly
from period_store import load,dump
from dataclasses import dataclass,replace
from scipy.special import expit,softmax,logsumexp
@dataclass(frozen=True)
class Config:
    target:str='full'
    n:int=2048
    order:int=14
    width:int=12
    steps:int=128
    batch:int=128
    lr:float=.001
    wd:float=.1
    penalty:float=.02
    cap:float=1.5
    hessian:bool=False
    decay:float=1.
    keep:int=0
def field(n):return ROOT/'gainlearn_cache'/n
def devfile(m,u):return field(f'dev_{m}_{u}.npz')
def outputfile(m,u):return field(f'model_{m}_{u}.npz')
def choose(z,n):
    return {k:z[k][:n]for k in ('even','odd','info','cross','z')}
def preprocess(data,c):
    values=[]
    for name in ('even','odd','info','cross'):
        x=data[name]
        if name+'_s'not in c:
            t=x.reshape(-1,x.shape[-1])
            center=np.median(t,axis=0)if name=='even'else np.zeros(t.shape[1])
            width=np.sqrt(((t-center)**2).mean(0)+1.e-5)
            c[name+'_s']=width;c[name+'_m']=center
        values.append(np.clip((x-c[name+'_m'])/c[name+'_s'],-5.,5.))
    return values
def output(data,model):
    h,o,b,t=preprocess(data,model)
    for i in range(3):
        h=h@model[f'w{i}'].T+model[f'b{i}']
        if i<2:h*=expit(h)
    q,v,a=np.split(h,[o.shape[-1],o.shape[-1]+b.shape[-1]],axis=2)
    u=(b*v).sum(2)
    raw=np.column_stack([(q*o).sum(2),u[:,0],(a*t).sum(2).mean(1),u[:,1]])
    cap=float(model['cap'])
    return float(model['decay'])*cap*np.tanh(raw/cap)
def base(z,n):
    t,w=grid(n)
    x,y=t.T
    phi=np.stack([np.ones_like(x),x,y,-.5*x*x,-x*y,-.5*y*y])
    a=z[:,0]@phi
    for j in range(1,z.shape[1]):
        np.logaddexp(a,z[:,j]@phi,out=a)
    a+=np.log(w)
    a-=logsumexp(a,axis=1)[:,None]
    return poly(t),a
def setup(d,cfg):
    c=dict(cap=cfg.cap,n=cfg.n,decay=cfg.decay)
    inputs=choose(d,cfg.n)
    h,o,b,t=preprocess(inputs,c)
    P,a=base(inputs['z'],cfg.order)
    v=np.exp(a)
    mu=v@P
    V=v@(P[:,:,None]*P[:,None,:]).reshape(len(P),-1)
    G=V.reshape(len(v),5,5)-mu[:,:,None]*mu[:,None,:]
    return c,(h,o,b,t),P,a,mu,G
def fit(d,cfg,s,device='cpu',prepared=None):
    import torch
    from torch import nn
    torch.manual_seed(s)
    c,x,P,offset,mu,G=setup(d,cfg)if prepared is None else prepared
    if len(offset)!=cfg.n or len(P)!=cfg.order**2:raise ValueError
    meta=dict(c,cap=cfg.cap,decay=cfg.decay,target=cfg.target,order=cfg.order,steps=cfg.steps,
         width=cfg.width,lr=cfg.lr,wd=cfg.wd,penalty=cfg.penalty,hessian=int(cfg.hessian),seed=s)
    arr=lambda q:torch.as_tensor(np.ascontiguousarray(q),device=device,dtype=torch.float32)
    h,o,b,t=map(arr,x)
    target=d[cfg.target][:cfg.n]
    dm=arr(mu-target);C=arr(G)
    z=arr(P.T);logp=arr(offset)
    model=nn.Sequential(nn.Linear(h.shape[-1],cfg.width),nn.SiLU(),
       nn.Linear(cfg.width,cfg.width),nn.SiLU(),nn.Linear(cfg.width,o.shape[-1]+b.shape[-1]+t.shape[-1]))
    nn.init.zeros_(model[-1].weight);nn.init.zeros_(model[-1].bias)
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.wd,foreach=True)
    schedule=cfg.lr*(.05+.95*(1.+np.cos(np.arange(cfg.steps)*np.pi/cfg.steps))*.5)
    def pred(i):
        v,q,r=torch.split(model(h[i]),[o.shape[-1],b.shape[-1],t.shape[-1]],dim=-1)
        u=(q*b[i]).sum(-1)
        raw=torch.cat([(v*o[i]).sum(-1),u[:,:1],(r*t[i]).sum(-1).mean(1,keepdim=True),u[:,1:]],dim=1)
        return cfg.cap*torch.tanh(raw/cfg.cap)
    ids=np.random.default_rng(s+1).integers(cfg.n,size=(cfg.steps,cfg.batch))
    label=arr(target)
    for j,i in enumerate(torch.as_tensor(ids,device=device)):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=float(schedule[j])
        a=pred(i)
        if cfg.hessian:
            loss=((dm[i]+.5*torch.bmm(C[i],a[:,:,None]).squeeze(2))*a).sum(1)
        else:loss=torch.logsumexp(logp[i]+a@z,dim=1)-(label[i]*a).sum(1)
        if cfg.penalty:loss=loss+.5*cfg.penalty*(a*a).sum(1)
        loss.mean().backward()
        nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
    for j in range(3):
        meta[f'w{j}']=model[j*2].weight.detach().cpu().numpy().copy()
        meta[f'b{j}']=model[j*2].bias.detach().cpu().numpy().copy()
    with torch.no_grad():v=pred(slice(128)).cpu().numpy()*cfg.decay
    err=abs(v-output(choose(d,128),meta)).max()
    if not err<1.e-5:raise ArithmeticError(('Network export',err))
    meta.update(export=err,distinct=len(np.unique(ids)))
    return meta

def cfgs():
    sf=Config()
    r={k:replace(sf,target=k)for k in ('full','compact','hard','rb','light','heat','naive','joint','est','teacher','frozen')}
    for k in ('full','teacher','rb'):
        for u in (0.,.08):
            for j in (64,180):
                r[k+'_'+str(u)+'_'+str(j)]=replace(sf,target=k,steps=j,penalty=u)
    for k in ('full','light','rb','hard','teacher'):
        r[k+'4']=replace(sf,target=k,n=4096)
        r[k+'8']=replace(sf,target=k,n=8192,steps=192)
        r[k+'4fast']=replace(sf,target=k,n=4096,hessian=True,steps=120)
    return r
def run(m,u,device='cpu'):
    tr=load(devfile(m,u))
    data=tr['train']
    cache={};weights={}
    for k,cfg in cfgs().items():
        if cfg.n not in cache:cache[cfg.n]=setup(data,cfg)
        x=fit(data,cfg,int(tr['seed'])+7000,device,cache[cfg.n])
        weights[k]=x
    dump(outputfile(m,u),weights)
def pilot(worker,total,device='cpu'):
    import torch
    torch.set_num_threads(1)
    for m in (1,2,3):
        for u in range(4):
            if (m-1+3*u)%total!=worker:continue
            if outputfile(m,u).exists() or not devfile(m,u).exists():continue
            t=time.perf_counter()
            run(m,u,device)
            print(m,u,device,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':pilot(int(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
