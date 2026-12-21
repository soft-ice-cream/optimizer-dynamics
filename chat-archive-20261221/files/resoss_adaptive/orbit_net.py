"""One EM majorization from the analytic resonant curve with a Fejer gate."""
from orbit_data import *
from phasepilot import natural4
from dataclasses import dataclass
@dataclass(frozen=True)
class Branch:
    key:str='clock_microphase'
    variation:float=1.
    alpha:float=.2
    correct:float=1.
    prior:float=0.
def gates(J,prior=0.):
    q=fejer(J)
    q[1:] *= (1.-prior)
    return q
def labels(a,cases,n,J,device='cuda',dtype=None):
    import torch
    if dtype is None:dtype=torch.float32
    def to(v):return torch.as_tensor(np.ascontiguousarray(v),device=device,dtype=dtype)
    F=2*J-1
    c={};X=standard(a['feature'][:n],c)
    dual=tablemap();dual[:4]/=np.sqrt(2.)
    reg=[];scale=[];Y=[];A=[]
    for q in cases:
        U=gates(J,q.prior)
        T=a[q.key][:n,:F]
        if q.correct!=1.:
            T=T.copy()
            T[:,1:]=T[:,1:]*q.correct+(1.-q.correct)*a['plain'][:n,1:F]
        Y.append(U.T@T)
        occ=a['joint_occ'] if q.key=='joint' else a['occ']
        A.append(occ[:n,:F]@U)
        reg.append(q.alpha);scale.append(q.variation)
    if np.min(A)<-1.e-9:raise ArithmeticError('Invalid gate')
    return c,dict(X=to(X),reg=to(reg)[:,None],variation=to(scale)[:,None,None,None],
        mat=to(tablemap().reshape(10,-1)),tri=to(dual.reshape(10,-1).T),
        I=to(np.eye(4)),mass=to(np.stack(A)),Y=to(np.stack(Y)))
def objective_gate(v,g,idx):
    import torch
    b=1.5*torch.tanh(v[...,:4]/1.5)
    eta=.55*torch.tanh(v[...,4:8]/.55)
    A=torch.cat((torch.exp(eta),.55*torch.tanh(v[...,8:]/.55)),axis=-1)
    R=(A@g['mat']).reshape(*v.shape[:-1],4,4)
    H=R@R.transpose(-2,-1)-g['I']
    x=(R@b.unsqueeze(-1)).squeeze(-1)
    t=torch.cat([x,-H.flatten(-2)@g['tri']],-1)
    logterm=(eta-.5*b*b).sum(-1)-.5*H.diagonal(dim1=-1,dim2=-2).sum(-1)
    ll=(t*g['Y'][:,idx]).sum(-1)+logterm*g['mass'][:,idx]
    return -ll.sum(-1)+.5*g['reg']*(v*v).sum(-1).mean(-1)
def activated(b,w):
    x=unscaled(b,w).reshape(len(b['feature']),1+int(w['J']),14)
    v=x[:,1:]
    return float(w.get('shrink',1.))*(x[:,:1]+float(w['variation'])*(v-v.mean(1,keepdims=True)))
def infer(b,w):
    v=activated(b,w)
    return transform(v.reshape(-1,14)).reshape(v.shape)
def train_mix(a,d,cases,s,n=8192,J=4,steps=(150,300),device='cuda'):
    import torch
    from torch import nn
    cfg=choose_cfg(n)
    c,g=labels(a,cases,n,J,device)
    torch.manual_seed(s)
    X=g['X'];count=len(cases)
    W=[];B=[]
    sizes=[X.shape[1],cfg.width,cfg.width,14*(J+1)]
    for j,(left,right)in enumerate(zip(sizes,sizes[1:])):
        u=torch.empty((1,left,right),device=device).uniform_(-np.sqrt(3./left),np.sqrt(3./left))
        if j==2:u.zero_()
        W.append(nn.Parameter(u.repeat(count,1,1)))
        B.append(nn.Parameter(torch.zeros((count,1,right),device=device)))
    params=W+B
    opt=torch.optim.AdamW(params,lr=cfg.lr,weight_decay=cfg.wd,foreach=True)
    ids=np.random.default_rng(s+1).integers(n,size=(cfg.steps,cfg.batch))
    rate=cfg.lr*(.08+.92*.5*(1.+np.cos(np.arange(cfg.steps)*np.pi/cfg.steps)))
    def pred(idx):
        v=X[idx][None].expand(count,-1,-1)
        for j in range(3):
            v=torch.bmm(v,W[j])+B[j]
            if j<2:v=torch.nn.functional.silu(v)
        x=(v*cfg.scale).reshape(count,-1,J+1,14)
        y=x[:,:,1:]
        return x[:,:,:1]+g['variation']*(y-y.mean(2,keepdim=True))
    for j,i in enumerate(torch.as_tensor(ids[:max(steps)],device=device)):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=float(rate[j])
        loss=objective_gate(pred(i),g,i)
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
            for l,q in enumerate(cases):
                m=dict(c,scale=cfg.scale,seed=s,steps=j+1,J=J,n=n,
                    distinct=len(np.unique(ids[:j+1])),**q.__dict__,**{k:u[l]for k,u in state.items()})
                err=abs(sample[l]-activated(dict(feature=a['feature'][:256]),m)).max()
                if err>.0002:raise ArithmeticError((q.key,err))
                m['export']=err
                group.append(m)
            yield j+1,group

def scoreval(b,models,device='cuda',chunk=64):
    import torch
    cast=lambda v:torch.as_tensor(np.ascontiguousarray(v),device=device,dtype=torch.float32)
    v=np.stack([infer(b,w)for w in models],axis=1)
    n,M,J=v.shape[:3]
    U,V=invert(v.reshape(-1,14))
    C=V+np.eye(4)-outer(U,U)
    F=natural4(U,C).reshape(n,M,J,15)
    F[:,:,:,5:9]+=.5
    F[:,:,:,5:9]*=np.sqrt(2.)
    G=np.stack([gates(J,float(w['prior']))for w in models],axis=1)
    B=b['E'][:,:2*J-1]
    mass=np.log(np.maximum(1.e-38,(B@G.reshape(2*J-1,-1)))).reshape(len(B),M,J)
    mass=cast(mass)
    out=[]
    for j in range(0,n,chunk):
        h=slice(j,j+chunk)
        T=cast(signal(b['points'][h]))
        D=cast(F[h]).reshape(len(T),-1,15)
        w=cast(b['logw'][h])
        a=(D[:,:,0][:,None]+T@D[:,:,1:].transpose(-2,-1)).reshape(len(T),-1,M,J)
        z=mass[torch.as_tensor(b['ids'][h],device=device,dtype=torch.long)]
        R=torch.logsumexp(a+z,dim=-1)+w[:,:,None]
        out.append((torch.logsumexp(R,dim=1)-torch.logsumexp(w,dim=1)[:,None]).cpu().numpy().astype(float))
    raw=np.concatenate(out);f=b['logref'][:,None]
    u=b['end'][:,None,:]
    safe=guarded((f+raw)[:,None,:],u)[:,0,:]-guarded(f[:,None,:],u)[:,0,:]
    return safe,raw
def trials(n):
    reg=.2 if n==2048 else .05
    return ([Branch(variation=0.,alpha=reg)]+[Branch(variation=x,alpha=t)for x in (.3,1.,2.)for t in (.05,.2,.8)]
     +[Branch(key=k,alpha=reg)for k in ('plain','along_microphase','clock_micro')]
     +[Branch(alpha=reg,correct=x)for x in (.5,0.)]+[Branch(variation=1.,alpha=reg,prior=.4)])
def run(groups='ABCD',reps=4,device='cuda'):
    import torch
    torch.set_num_threads(1)
    tic=time.perf_counter()
    for r in range(reps):
        for k in groups:
            v=load(orbitfile(k,r));a=v['a'];b=v['b']
            for n in (8192,2048):
                target=ROOT/f'orbit_pilot_{k}_{r}_{n}.csv'
                if target.exists():continue
                rows=[]
                for J in (5,3):
                    for j,w in train_mix(a,DESIGNS[k],trials(n),int(v['s'])+30000,n,J,device=device):
                        safe,raw=scoreval(b,w,device)
                        for i,q in enumerate(w):
                            rows.append(dict(group=k,r=r,n=n,J=J,steps=j,id=i,**trials(n)[i].__dict__,
                                 gain=safe[:,i].mean(),raw=raw[:,i].mean(),diff=(safe[:,i]-safe[:,0]).mean(),
                                 se=(safe[:,i]-safe[:,0]).std(ddof=1)/np.sqrt(len(safe)),export=q['export']))
                save(target.stem,rows)
                top=max(rows,key=lambda q:q['gain'])
                print(k,r,n,round(time.perf_counter()-tic,1),top['id'],top['J'],top['steps'],
                   '%.5g %.5g'%(top['gain'],top['diff']),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
