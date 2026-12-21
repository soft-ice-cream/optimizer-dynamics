"""Fit a local variational response map, with an analytic temporal trial as its skip connection."""
from response_layer import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
def nuisance(x):
    z=x['W']
    r=expand(z)
    b=mat(x['C'],r)
    cur=b[:,:,:,:4].copy()
    cur[:,:,:-1]+=b[:,:,1:,4:8]
    C0=np.diagonal(x['C'],axis1=3,axis2=4)
    diag=C0[:,:,:,:4].copy()
    diag[:,:,:-1]+=C0[:,:,1:,4:8]
    a=np.concatenate([cur,b[:,:,:,8:]],-1)
    diag=np.concatenate([diag,C0[:,:,:,8:]],-1)
    a+=(1.3**2/3.)*(z*x['H'][:,None]).sum((2,3))[:,:,None,None]*x['H'][:,None]
    diag+=(1.3**2/3.)*x['H'][:,None]**2
    a=x['M'][:,None]-a
    a[:,:,-1,:4]=0.
    return a/diag,np.log(diag)
def features(x,mode):
    d=x['X']
    if mode=='stencil':return extend(d)
    if mode in ('step','linear','stepconv'):
        g,h=nuisance(x)
        return np.concatenate([d,g,h],axis=3)
    return d
def tquad(w,c,h):
    b=torch.cat([w[...,:4],F.pad(w[:,:,:-1,:4],(0,0,1,0)),w[...,4:]],dim=-1)
    g=(b.unsqueeze(-2)@c).squeeze(-2)
    return (g*b).sum((2,3))+(1.3**2/3.)*(h[:,None]*w).sum((2,3)).square()
def energy(w,c,h,m):
    return tquad(w,c,h)*.5-(w*m[:,None]).sum((2,3))
def scale(eps):
    return np.sqrt(eps/.06)*np.array([.75,.4,.45,.23,.25,.25,.25,.13,.14])
def windowed(a):
    return torch.cat([F.pad(a[:,:,:-1],(0,0,1,0)),a,F.pad(a[:,:,1:],(0,0,0,1))],-1)
def extend(a):
    return np.concatenate([np.pad(a[:,:,:-1],((0,0),(0,0),(1,0),(0,0))),a,
                           np.pad(a[:,:,1:],((0,0),(0,0),(0,1),(0,0)))],axis=-1)
class Response(nn.Module):
    def __init__(self,p,eps,mode,width):
        super().__init__()
        self.mode=mode
        self.neighbors=mode in ('stepconv','conv')
        if mode in ('linear','stencil','affine'):self.body=nn.Sequential(nn.Linear(p,9))
        else:
            self.body=nn.Sequential(nn.Linear(p,width),nn.SiLU(),
                nn.Linear(width*(3 if self.neighbors else 1),width),nn.SiLU(),nn.Linear(width,9))
        nn.init.zeros_(self.body[-1].weight);nn.init.zeros_(self.body[-1].bias)
        mask=np.broadcast_to(scale(eps),(12,9)).copy()
        mask[-1,:4]=0.
        self.register_buffer('mask',torch.tensor(mask))
    def forward(self,a,w):
        if self.neighbors:
            b=self.body[:2](a)
            r=self.body[2:](windowed(b))
        else:r=self.body(a)
        return w+r*self.mask
def as_tensors(x,mode,eps,dtype=torch.float32):
    z=features(x,mode)
    m=z.mean((0,1,2));s=z.std((0,1,2))+.0001
    a=(z-m)/s
    vals={k:torch.tensor(x[k],dtype=dtype) for k in ('C','M','H','W','B','Y','log')}
    return m,s,torch.tensor(a,dtype=dtype),vals
def fit_layer(x,eps,mode,seed,width=32,steps=500,bs=96,lr=.004,loss='variational',teacher=None):
    torch.manual_seed(seed);g=np.random.default_rng(seed)
    m,s,a,f=as_tensors(x,mode,eps)
    z=Response(a.shape[-1],eps,mode,width).float()
    opt=torch.optim.AdamW(z.parameters(),lr=lr,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.03*lr)
    if teacher is not None:teacher=torch.tensor(teacher,dtype=torch.float32)
    for idx in torch.tensor(g.integers(0,len(a),size=(steps,bs))):
        opt.zero_grad(set_to_none=True)
        w=z(a[idx],f['W'][idx])
        b=f['B'][idx]
        if loss=='variational':
            obj=(energy(w,f['C'][idx],f['H'][idx],f['M'][idx])/(.04+b)).mean()
        elif loss=='response':
            h=(f['Y'][idx]*w).sum((2,3));r=(f['M'][idx,None]*w).sum((2,3))
            y=teacher[idx]
            obj=(((y[:,:,1]-h).square()+(y[:,:,2]-r).square()/(.04+b))/(.04+b)).mean()
        elif loss=='weights':
            d=(w-teacher[idx])/(z.mask+.04)
            obj=d.square().mean()
        else:raise KeyError(loss)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(z.parameters(),1.)
        opt.step();sch.step()
    z.eval()
    q=dict(mu=m,sd=s,mode=mode,neighbors=z.neighbors)
    q.update({k:v.detach().numpy() for k,v in z.state_dict().items()})
    with torch.no_grad():
        v=z(a[:32],f['W'][:32]).numpy()
        y=forward({k:u[:32] for k,u in x.items()},q)
        assert abs(y-v).max()<5.e-5
    return q
def forward(x,model):
    p=str(model['mode'])
    a=(features(x,p)-model['mu'])/model['sd']
    def layer(a,i):
        key='body.'+str(i)
        return a@model[key+'.weight'].T+model[key+'.bias']
    def act(a):return a*expit(a)
    f=layer(a,0)
    if p not in ('linear','stencil','affine'):
        f=act(f)
        if model['neighbors']:f=extend(f)
        f=layer(act(layer(f,2)),4)
    mask=model['mask']
    if a.shape[2]!=len(mask):
        mask=np.broadcast_to(mask[0],(a.shape[2],9)).copy()
        mask[-1,:4]=0.
    return x['W']+f*mask
def verify():
    torch.set_num_threads(1)
    y=sa.draw(128,948100000,.06,.5,view='raw')[:,0]
    x=fast_x(y,.06)
    m,s,a,t=as_tensors(x,'step',.06,torch.float64)
    w=t['W'].requires_grad_()
    obj=energy(w,t['C'],t['H'],t['M'])
    u=torch.autograd.grad(obj.sum(),w)[0].detach().numpy()
    v,d=nuisance(x)
    u[:,:,-1,:4]=0.
    e1=abs(obj.detach().numpy()-.5*quadratic(x['W'],x)+product(x,x['W'])[1]).max()
    e2=abs(u*np.exp(-d)+v).max()
    z=dense_target(x)
    e3=abs(energy(torch.tensor(z),t['C'],t['H'],t['M']).detach().numpy()+.5*product(x,z)[1]).max()
    e=dict(loss=e1,residual=e2,minimum=e3)
    print(e);assert max(e.values())<1.e-9
    for mode in ('step','linear','stepconv','plain','conv'):fit_layer(x,.06,mode,948110000,steps=4)
    record('learn_response_check',e)
if __name__=='__main__':verify()
