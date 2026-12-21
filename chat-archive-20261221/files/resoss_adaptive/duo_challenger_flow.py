"""Autoregressive rational-quadratic CDF network on two bounded parameters.

The first-coordinate network consumes measured features. The second conditioner
also sees polynomial features of the first transformed coordinate. Joint
reflection is built into each spline by reversing its knot arrays.
"""
from common import *
from duo_plan import read_data, AMP, DEV, CASES, seed, path
from duo_challenger_base import prepare,pick
from period_store import dump,load
from scipy.special import softmax,expit
import period_readout as pr
D0=float(np.log(np.expm1(.99)))
FLOOR=.002
def reverse(k):
    a=np.arange(k)[::-1]
    return np.r_[a,a+k,np.arange(k+1)[::-1]+2*k]if k>1 else a.repeat(2)+[1,0]
def width(k):return 3*k+1 if k>1 else 2
def transform(c,x,k):
    """c shape [...,raw_dim]; x broadcastable to c.shape[:-1] for one point."""
    size=np.broadcast_shapes(c.shape[:-1],x.shape)
    if k>1:
        a,b,d=np.split(c,[k,2*k],axis=-1)
        w=FLOOR+(1.-k*FLOOR)*softmax(a,axis=-1)
        h=FLOOR+(1.-k*FLOOR)*softmax(b,axis=-1)
        d=.01+np.logaddexp(d+D0,0.)
        edge=np.cumsum(w,axis=-1)
        j=(x[...,None]>=edge[...,:-1]).sum(-1)
        def get(v,idx=j):
            return np.take_along_axis(np.broadcast_to(v,(*size,v.shape[-1])),idx[...,None],axis=-1)[...,0]
        wx=get(w)
        hy=get(h)
        right=get(edge)
        low=get(np.cumsum(h,axis=-1))-hy
        p=get(d)
        q=get(d,j+1)
        r=hy/wx
        t=np.clip(1.+(x-right)/wx,0.,1.)
    else:
        p,q=np.moveaxis(.01+np.logaddexp(c+D0,0.),-1,0)
        r=hy=1.;t=x;low=0.
    a=1.-t
    den=r+(p+q-2.*r)*t*a
    F=low+hy*t*(r*t+p*a)/den
    density=r*r*(q*t*t+2.*r*t*a+p*a*a)/(den*den)
    return np.log(density),F
def torch_log(c,x,k):
    import torch
    pos=lambda w:.01+torch.nn.functional.softplus(w+D0)
    if k>1:
        a,b,d=torch.split(c,[k,k,k+1],dim=-1)
        w=FLOOR+(1.-k*FLOOR)*a.softmax(-1)
        h=FLOOR+(1.-k*FLOOR)*b.softmax(-1)
        ends=w.cumsum(-1)
        j=(x[...,None]>=ends[...,:-1]).sum(-1,keepdim=True)
        get=lambda v,i=j:v.gather(-1,i).squeeze(-1)
        wx=get(w)
        r=get(h)/wx
        d=pos(d)
        p=get(d)
        q=get(d,j+1)
        t=torch.clamp(1.+(x-get(ends))/wx,0.,1.)
    else:
        p,q=pos(c).unbind(-1)
        r=torch.ones_like(x);t=x
    a=1.-t
    den=r+(p+q-2.*r)*t*a
    return 2.*(r.log()-den.log())+(q*t*t+2.*r*t*a+p*a*a).log()
def features(x,cfg):
    a,b=pr.transform(x,cfg)
    return np.concatenate([np.stack([a,-a],1),np.stack([b,b],1)],axis=-1)
def output(x,cfg):
    h=features(x,cfg)
    for i in range(int(cfg['layers'])+1):
        h=h@cfg[f'w{i}'].T+cfg[f'b{i}']
        if i<int(cfg['layers']):h*=expit(h)
    v=h.reshape(len(x['p']),2,-1,width(int(cfg['k'])))
    flip=reverse(int(cfg['k']))
    sg=np.array([1.,1.,-1.,1.])[:v.shape[2]]
    z=.5*(v[:,0]+sg[:,None]*v[:,1][...,flip])
    cap=float(cfg['cap'])
    return cap*np.tanh(z/cap)
def condition(c,u):
    x=2.*u-1.
    if x.ndim==1:return c[:,1]+x[:,None]*c[:,2]+((1.5*x*x-.5)[:,None]*c[:,3]if c.shape[1]==4 else 0.)
    return c[:,None,1]+x[...,None]*c[:,None,2]+((1.5*x*x-.5)[...,None]*c[:,None,3]if c.shape[1]==4 else 0.)
def loglik(c,u,k):
    a,F=transform(c[:,0],u[:,0],k)
    b,G=transform(condition(c,u[:,0]),u[:,1],k)
    return a+b,np.column_stack([F,G])
def data(d,n=None,coord=None):
    if n is None:n=len(d['theta'])
    if coord is None:coord=prepare(d['y'],d['theta'])
    return dict(theta=d['theta'][:n],y={k:v[:n]for k,v in d['y'].items()},
                u=coord['u'][:n],base=coord['log'][:n])
def fit(d,s,k=1,steps=180,n=8192,residual=True,quadratic=False,layers=2,hidden=24,
        lr=.003,batch=128,wd=.05,drop=0.,cap=5.,permute=False):
    import torch
    from torch import nn
    torch.manual_seed(s)
    obs=pick(d['y'],slice(0,n))
    optcfg=dict(**pr.norm(obs),n=n,k=k,steps=steps,residual=int(residual),layers=layers,hidden=hidden,
        quadratic=int(quadratic),seed=int(s),lr=lr,batch=batch,wd=wd,drop=drop,cap=cap,permute=int(permute))
    asfloat=lambda x:torch.tensor(np.ascontiguousarray(x),dtype=torch.float32)
    h=asfloat(features(obs,optcfg))
    u=asfloat(d['u'][:n] if residual else .5*(1.+d['theta'][:n]/AMP))
    W=width(k)
    fields=4 if quadratic else 3
    modules=[]
    for i in range(layers):
        modules.extend([nn.Linear(h.shape[-1]if i==0 else hidden,hidden),nn.SiLU()])
        if drop>0.:modules.append(nn.Dropout(drop))
    modules.append(nn.Linear(hidden if layers else h.shape[-1],W*fields))
    net=nn.Sequential(*modules)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    flips=torch.tensor(reverse(k).copy())
    sign=asfloat([1.,1.,-1.,1.])[:fields,None]
    def raw(i):
        p=net(h[i]).view(-1,2,fields,W)
        z=.5*(p[:,0]+sign*p[:,1].index_select(-1,flips))
        return cap*torch.tanh(z/cap)
    def pred(i):
        r=raw(i)
        data=u[i]
        a=2*data[:,0,None]-1.
        c1=r[:,1]+a*r[:,2]
        if quadratic:c1=c1+(1.5*a*a-.5)*r[:,3]
        return torch_log(torch.stack([r[:,0],c1],dim=1),data,k).sum(-1)
    rng=np.random.default_rng(s+1)
    if permute:
        ids=np.concatenate([rng.permutation(n)for _ in range(1+steps*batch//n)])[:steps*batch].reshape(steps,batch)
    else:
        ids=rng.integers(n,size=(steps,batch))
    for i in torch.from_numpy(ids):
        opt.zero_grad(set_to_none=True)
        loss=-pred(i).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step();sch.step()
    net.eval()
    for j,layer in enumerate(p for p in net if isinstance(p,nn.Linear)):
        optcfg[f'w{j}']=layer.weight.detach().numpy().copy()
        optcfg[f'b{j}']=layer.bias.detach().numpy().copy()
    with torch.no_grad():
        check=pred(slice(128)).numpy()
        tensor=raw(slice(128)).numpy()
    c=output(pick(obs,slice(128)),optcfg)
    val=loglik(c,u[:128].numpy().astype(float),k)[0]
    optcfg.update(export=float(abs(check-val).max()),out_err=float(abs(c-tensor).max()),unique=len(np.unique(ids)))
    if optcfg['export']>1.e-3 or optcfg['out_err']>1.e-4:raise ArithmeticError('Export check failed')
    return optcfg
def evaluate(d,cfg):
    c=output(d['y'],cfg)
    r=bool(cfg['residual'])
    u=d['u'] if r else .5*(1.+d['theta']/AMP)
    p,uv=loglik(c,u,int(cfg['k']))
    return p+(d['base']if r else 0.),uv
def specs(stage=1):
    if stage==1:
        return dict(direct2=dict(k=2,steps=360,lr=.004,residual=False,hidden=48),
            direct4=dict(k=4,steps=420,lr=.004,residual=False,hidden=48,quadratic=True),
            direct6=dict(k=6,steps=520,lr=.004,residual=False,hidden=48),
            rq1=dict(k=1),rq2=dict(k=2),rq3=dict(k=3),
            rq1small=dict(k=1,n=2048),rq2small=dict(k=2,n=2048),
            rq1short=dict(k=1,steps=100),rq2short=dict(k=2,steps=100),
            rq1wide=dict(k=1,steps=280,hidden=48),rq2wide=dict(k=2,steps=280,hidden=48),
            rq1linear=dict(k=1,layers=0),rq2linear=dict(k=2,layers=0))
    if stage==2:
        return dict(raw1=dict(k=1,steps=300,hidden=48,lr=.005,residual=False),
            raw2early=dict(k=2,steps=240,hidden=48,lr=.004,residual=False),
            raw2small=dict(k=2,steps=360,hidden=32,lr=.004,residual=False),
            raw2drop=dict(k=2,steps=480,hidden=48,lr=.005,residual=False,drop=.1),
            raw3drop=dict(k=3,steps=450,hidden=48,lr=.005,residual=False,drop=.15),
            r1small=dict(k=1,steps=80,n=2048),r1tiny=dict(k=1,steps=50,n=2048),
            r1base=dict(k=1,steps=120),r1wide=dict(k=1,steps=150,hidden=48),
            r1short=dict(k=1,steps=80),r1drop=dict(k=1,steps=220,hidden=48,drop=.15),
            r1shuffle=dict(k=1,steps=128,permute=True),
            r2drop=dict(k=2,steps=180,hidden=32,drop=.15))
    raise ValueError(stage)
def pilot(stage=1,folds=1):
    import torch
    torch.set_num_threads(1)
    rows=[]
    for m,u in DEV:
        if u>=folds:continue
        train=data(read_data(m,u,True,True))
        test=data(read_data(m,u,False,True))
        base=test['base'].mean()
        for name,spec in specs(stage).items():
            start=time.perf_counter()
            cfg=fit(train,seed(m,u,True)+7000,**spec)
            elapsed=time.perf_counter()-start
            p,uv=evaluate(test,cfg)
            rows.append(dict(m=m,u=u,key=name,base=base,gain=p.mean(),improvement=p.mean()-base,
                seconds=elapsed,export=cfg['export'],unique=cfg['unique']))
            print(m,u,name,round(base,5),round(float(p.mean()-base),6),round(elapsed,2),flush=True)
        save(f'duo_challenger_dev{stage}',rows)
if __name__=='__main__':pilot(*map(int,sys.argv[1:]))
