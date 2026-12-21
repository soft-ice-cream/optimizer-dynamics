"""Paired training for state-dependent selection among normalized experts."""
from gate_data import *
from scipy.special import log_softmax,softmax
from dataclasses import dataclass
PRIOR=np.array([.08,.04,.4,.35,.04,.01,.06,.02])
@dataclass(frozen=True)
class Config:
    tensor:str='slow'
    key:str='slow'
    reg:float=.001
    coeff:float=1.
    raw:bool|str=False
    gaussian:bool=False
    const:bool=False
    physical:bool=False
    def name(self):return '_'.join([self.tensor,self.key]+(['raw']if self.raw else [])+(['gaussian']if self.gaussian else [])+(['const']if self.const else [])+(['physical']if self.physical else []))
def weights(c,n):
    w=np.zeros(n)
    w[0]=1.
    if c.key=='anti':w[0]=w[4]=.5
    elif c.key!='plain':
        j=dict(slow=1,full=2,linear=3)[c.key]
        w[j]=-c.coeff;w[5:]=c.coeff/(n-5)
    assert abs(w.sum()-1.)<1.e-10
    return w
def params(X,c):
    mask=np.ones(X.shape[1])
    if c.raw:
        mask[:]=0.;mask[12:23 if c.raw=='design' else 18]=1.
    if c.const:mask[:]=0.
    p=np.log(PRIOR)
    if c.gaussian:p[[2,3,4]]=-1000.
    return dict(mean=X.mean(0),scale=np.maximum(X.std(0),.0001),mask=mask,prior=p)
def normalize(X,h):
    return np.clip((X-h['mean'])/h['scale'],-5.,5.)*h['mask']
def logits(X,p):
    a=normalize(X,p)
    for j in range(3):
        a=a@p[f'W{j}']+p[f'B{j}']
        if j<2:a*=expit(a)
    return a+p['prior']
def predict(a,p):
    q=log_softmax(logits(a['Xphysical' if p.get('physical',False)else 'X'],p),axis=1)
    return logsumexp(q+a[str(p['tensor'])],axis=1)
def trainbank(a,n,configs,s,steps=(60,150,300),device='cuda',width=24,batch=256,lr=.008):
    import torch
    def raw(c):return a['Xphysical'if c.physical else 'X'][:n]
    P=[params(raw(c),c)for c in configs]
    cast=lambda v:torch.as_tensor(np.ascontiguousarray(v),device=device,dtype=torch.float32)
    C=len(configs)
    keys=list(dict.fromkeys(c.tensor for c in configs))
    X=cast(np.stack([normalize(raw(c),h)for c,h in zip(configs,P)]))
    v=cast(np.stack([a[k][:n]for k in keys]))
    k=torch.as_tensor([keys.index(c.tensor)for c in configs],device=device)
    w=cast(np.stack([weights(c,v.shape[2])for c in configs]))[:,None]
    prior=cast(np.stack([p['prior']for p in P]))[:,None]
    reg=cast(np.array([c.reg for c in configs]))
    torch.manual_seed(s)
    sizes=[X.shape[2],width,width,len(EXPERTS)]
    A=[];B=[]
    for j,(l,r) in enumerate(zip(sizes,sizes[1:])):
        h=torch.empty((1,l,r),device=device).uniform_(-sqrt(3./l),sqrt(3./l))
        if j==2:h.zero_()
        A.append(torch.nn.Parameter(h.repeat(C,1,1)))
        B.append(torch.nn.Parameter(torch.zeros((C,1,r),device=device)))
    opt=torch.optim.AdamW(A+B,lr=lr,weight_decay=.03,foreach=True)
    turns=max(steps)
    ids=np.random.default_rng(s+1).integers(n,size=(turns,batch))
    rates=lr*(.1+.9*.5*(1.+np.cos(np.arange(turns)*pi/300.)))
    def forward(x):
        for j in range(3):
            x=torch.bmm(x,A[j])+B[j]
            if j<2:x=torch.nn.functional.silu(x)
        return x
    for step,i in enumerate(torch.as_tensor(ids,device=device)):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=float(rates[step])
        o=forward(X[:,i])
        z=o+prior
        # Subtract a sample-only constant to improve numerical conditioning.
        y=v[k[:,None],i[None]]
        y=y-y.amax(-1,keepdim=True)
        b=torch.logsumexp(z.unsqueeze(-2)+y,dim=-1)
        ll=(w*b).sum(-1)-torch.logsumexp(z,dim=-1)
        loss=-ll.mean(1)+.5*reg*(o*o).mean((1,2))
        loss.sum().backward()
        opt.step()
        if step+1 in steps:
            with torch.no_grad():test=(forward(X[:,:128])+prior).cpu().numpy()
            output=[]
            for j,(c,u) in enumerate(zip(configs,P)):
                model=dict(u,**c.__dict__,seed=s,n=n,steps=step+1,
                      distinct=len(np.unique(ids[:step+1])))
                for m in range(3):
                    model[f'W{m}']=A[m][j].detach().cpu().numpy().copy()
                    model[f'B{m}']=B[m][j].detach().cpu().numpy()[0].copy()
                err=abs(logits(raw(c)[:128],model)-test[j]).max()
                if not np.isfinite(err) or err>.001:raise ArithmeticError((c,err))
                model['export']=err
                output.append(model)
            yield step+1,output
def emp(a,n,kind):
    # Global maximum of the complete-data mixture log likelihood, convex
    # over mixture probabilities. Use a small tolerance for numerical cleanup.
    L=a[kind][:n,0]
    Q=np.exp(L-L.max(1,keepdims=True))
    def cost(p):
        h=Q@p
        u=np.maximum(h,1.e-200)
        return -np.log(u).mean(),-(Q/u[:,None]).mean(0)
    h=minimize(cost,PRIOR.copy(),method='SLSQP',jac=True,bounds=[(1.e-9,1.)]*len(PRIOR),
         constraints=dict(type='eq',fun=lambda p:p.sum()-1.,jac=lambda p:np.ones_like(p)),
         options=dict(ftol=1.e-11,maxiter=200))
    p=np.maximum(h.x,1.e-9)
    return p/p.sum()
def tuneconfigs():
    for tensor in ('slow','local'):
        for key,scale in [('plain',1.),('slow',1.),('slow',.5),('full',1.),('linear',1.),('anti',1.)]:
            for r in (.01,.001,.0001):
                yield Config(tensor,key,r,scale)
        for raw,gauss in [(True,False),(False,True)]:
            for r in (.01,.001,.0001):yield Config(tensor,'plain',r,raw=raw,gaussian=gauss)
    for r in (.01,.001,.0001):yield Config('micro','slow',r)
def devtrain(k,r,device='cuda'):
    c=load(devpath(k,r))
    b=c['b'];a=c['a'];s=int(c['s'])
    assert s==pilotseed(k,r)
    configs=list(tuneconfigs())
    fixed=[]
    Y=b['Y']
    L0=guarded(b['local'][:,0:1],Y)[:,0]
    for key in TENSORS:
        v=guarded(b[key],Y)
        for j,name in enumerate(EXPERTS):
            fixed.append(dict(group=k,r=r,tensor=key,n=0,key=name,gain=(v[:,j]-L0).mean(),check=b['check'].max()))
    rows=[]
    for n in (512,2048,8192):
        for key in TENSORS:
            for name,p in (('global',emp(a,n,key)),('prior',PRIOR)):
                L=logsumexp(np.log(p)+b[key],axis=1)
                g=guarded(L[:,None],Y)[:,0]-L0
                fixed.append(dict(group=k,r=r,tensor=key,n=n,key=name,gain=g.mean(),check=b['check'].max()))
        for j,models in trainbank(a,n,configs,s+30000,device=device):
            for u,(cfg,p)in enumerate(zip(configs,models)):
                ll=predict(b,p);v=guarded(ll[:,None],Y)[:,0]
                rows.append(dict(group=k,r=r,n=n,index=u,name=cfg.name(),tensor=cfg.tensor,key=cfg.key,
                      reg=cfg.reg,coeff=cfg.coeff,steps=j,gain=(v-L0).mean(),export=p['export']))
    return rows,fixed
def devrun():
    import torch
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name())
    t0=time.perf_counter()
    rows=[];basics=[]
    for r in range(2):
        for k in GROUPS:
            u,v=devtrain(k,r)
            rows.extend(u);basics.extend(v)
            print(k,r,round(time.perf_counter()-t0,2),flush=True)
    save('gate_dev_grid',rows);save('gate_dev_fixed',basics)
if __name__=='__main__':devrun()
