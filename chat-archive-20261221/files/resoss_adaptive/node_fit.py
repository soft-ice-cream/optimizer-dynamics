"""Fit the two response factors using only independent empty-graph recordings."""
from node_features import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
def neighbors(h):
    return torch.cat([F.pad(h[:,:-1],(0,0,1,0)),h,F.pad(h[:,1:],(0,0,0,1))],-1)
class ResponseNet(nn.Module):
    def __init__(self,features,width,depth,output=4):
        super().__init__()
        self.layers=nn.ModuleList([nn.Linear(features,width)]+[nn.Linear(3*width,width)for j in range(depth)]
                                  +[nn.Linear(width,output)])
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
    def forward(self,x):
        h=F.silu(self.layers[0](x))
        for layer in self.layers[1:-1]:
            h=h+F.silu(layer(neighbors(h)))
        return self.layers[-1](h)
def export(z,kind,mu,sd,skip,scale):
    model=dict(kind=kind,mu=mu,sd=sd,depth=len(z.layers)-2,skip=int(skip),scale=scale)
    for j,r in enumerate(z.layers):
        model[f'w{j}']=r.weight.detach().cpu().numpy().copy()
        model[f'b{j}']=r.bias.detach().cpu().numpy().copy()
    return model
def tensor(a):
    return torch.tensor(a,dtype=torch.float32)
def pair(w,v):
    a=w[...,:2];b=w[...,2:]
    def cm(z):
        return torch.view_as_real(torch.view_as_complex(z.contiguous())*torch.view_as_complex(v.contiguous())).flatten(1)
    a=cm(a);b=cm(b)
    p=a@b.T
    return p+p.T
def fit(d,x,seed,kind='full',cond=True,loss='mse',skip=True,width=32,depth=2,steps=640,bs=96,lr=.003):
    torch.manual_seed(seed)
    g=np.random.default_rng(seed)
    H,mu,sd=encode(x,kind)
    a=tensor(H);v=tensor(real(x['v']))
    base=tensor(x['base'] if skip else np.zeros_like(x['base']))
    target=tensor(labels(x,d,cond))
    scale=np.array([.12,.12,.24,.48] if skip else [1.,.12,.24,.48])
    y=(target-base)/tensor(scale)
    z=ResponseNet(H.shape[-1],width,depth)
    idx=torch.tensor(g.integers(len(a),size=(steps,bs)))
    opt=torch.optim.AdamW(z.parameters(),lr=lr,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.04*lr)
    for i in idx:
        opt.zero_grad(set_to_none=True)
        b=z(a[i])
        if loss=='mse':
            obj=(b-y[i]).square().mean()
        else:
            w=b*tensor(scale)+base[i]
            s=pair(w,v[i])
            h=pair(target[i],v[i])
            dif=(s-h).square()
            keep=i[:,None]!=i[None]
            obj=dif[keep].mean()/T
            if loss=='mixed':obj=obj+.3*(b-y[i]).square().mean()
        obj.backward()
        nn.utils.clip_grad_norm_(z.parameters(),1.)
        opt.step();sched.step()
    model=export(z,kind,mu,sd,skip,scale)
    with torch.no_grad():
        q=(z(a[:96])*tensor(scale)+base[:96]).numpy()
    t={k:v[:96] for k,v in x.items()}
    a,b=restore(t,q);p,r=infer(t,model)
    err=max(abs(p-a).max(),abs(r-b).max())
    assert err<3.e-5 and np.isfinite(err)
    model['storage_error']=err
    return model
def auc(y,s):
    yy=y.ravel().astype(bool)
    r=rankdata(s.ravel())
    m=yy.sum();n=len(yy)-m
    return (r[yy].sum()-m*(m+1)*.5)/(m*n)
def metrics(y,s,lam):
    assert s.shape==y.shape and np.isfinite(s).all()
    t=lam*s
    d=t*(2*y-1)
    return dict(auc=auc(y,s),acc=((t>0)==y).mean(),bce=np.logaddexp(0.,-d).mean(),
         avg=d.mean(),sd=t.std(),corr=np.corrcoef(t.ravel(),y.ravel())[0,1],
         null=t[y==0].mean(),positive=t[y==1].mean())
def pilots():
    torch.set_num_threads(1)
    now=time.perf_counter()
    d=singletons(6144,1145000000,smoothed=True)
    x=blocks(d['y'])
    print('sim',round(time.perf_counter()-now,2),flush=True)
    models={}
    for j,(kind,cond,objective,skip) in enumerate([
            ('full',True,'mse',True),('slow',True,'mse',True),('full',False,'mse',True),
            ('full',True,'mixed',True),('full',True,'pair',True),('angle',True,'mixed',False)]):
        key=f'{kind}_{int(cond)}_{objective}_{int(skip)}'
        model=fit(d,x,1145100000,kind,cond,objective,skip)
        models[key]=model
        np.savez_compressed(ROOT/f'node_dev_{key}.npz',**model)
        print('model',key,round(time.perf_counter()-now,2),flush=True)
    M=linear_fit(d['y'],d,True)
    rows=[]
    for k,(n,lam,eps,clock) in enumerate([(5,.5,.06,'independent'),(10,.5,.06,'independent'),(5,1.,.06,'independent'),
                 (5,.125,.06,'independent'),(5,.5,.015,'independent'),(5,.5,.06,'common'),(2,.5,.06,'independent')]):
        y,e=simulate(1536,n,1145200000+k*10000,eps,lam,clock=clock)
        y=y.reshape(-1,T,P)
        p=blocks(y,eps)
        est={'instant':compute((p['z'],p['u']),n),'linear':linear_score(y,M,n)}
        for name,m in models.items():est[name]=compute(infer(p,m),n)
        for key,s in est.items():
            rows.append(dict(condition=k,n=n,lam=lam,eps=eps,clock=clock,method=key,**metrics(e,s,lam)))
        print(k,n,lam,eps,clock,[round(float(auc(e,v)),4) for v in est.values()],flush=True)
        save('node_dev',rows)
if __name__=='__main__':pilots()
