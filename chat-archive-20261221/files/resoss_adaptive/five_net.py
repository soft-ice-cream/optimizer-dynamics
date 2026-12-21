"""A five-statistic, rotation-aware response learner for the weak-diffusion limit."""
from node_calibration import *
from scipy.special import expit,log_ndtr
OMEGA=2*np.pi/S
TIME=np.arange(L,dtype=float)
V=np.column_stack([np.cos(TIME*OMEGA),np.sin(TIME*OMEGA)])
C=V[::2]
M=len(C)/2.
A=-np.column_stack([TIME*V[:,1],V[:,1]/np.tan(OMEGA)-TIME*V[:,0]])[::2]/(2.*S)
Z=np.kron(np.eye(T),C[:P])
AM=A-C@(C.T@A/M)
MASS=np.sqrt((AM**2).sum()*.5)
RLO,RHI=np.sqrt(.9),np.sqrt(3.7)
VAR=P*(.018**2+.018*.16+.16**2)/3.
def projected(y,view):
    w=y.reshape(len(y),-1)
    if view=='full':return w,len(C)
    if view=='frame':return ((w@Z)@Z.T)/(P/2),2*T
    if view=='global':return ((w@C)@C.T)/M,2
    raise ValueError(view)
def stats(y,view='full'):
    z,d=projected(y,view)
    return z@C,z@A,(z*z).sum(1),d
def local(x,u):
    return np.column_stack([np.sum(x*u,1),x[:,1]*u[:,0]-x[:,0]*u[:,1]])
def invert(x,u):
    return x[:,:1]*u+x[:,1:2]*np.column_stack([-u[:,1],u[:,0]])
def from_stats(v,w,b,d,eps,mode='basic'):
    r=v/M
    amp=np.maximum(np.linalg.norm(r,axis=1),1.e-10)
    u=r/amp[:,None]
    residual=np.maximum(0.,b-M*amp**2)
    rho=np.clip(residual/(d-2),P*.018**2,P*.16**2) if d>2 else np.full(len(v),VAR)
    sigma=np.sqrt(rho/M)
    # Exact two-vector observed after removing the constant carrier.
    t=w-r@(C.T@A)
    if d==2:t=np.zeros_like(t)
    c=local(t,u)/(MASS*np.sqrt(rho[:,None]))
    lo=(amp-RLO)/sigma;hi=(RHI-amp)/sigma
    aux=local(u@(C.T@A),u)/(np.sqrt(M)*MASS)
    a=np.column_stack([amp,np.log(rho),np.minimum(lo,5.),np.minimum(hi,5.),aux,c])
    if mode=='basic':
        if d>2:a=np.column_stack([a,np.log(np.maximum(residual,1.e-10)/(d-2))])
    elif mode=='rich':
        a=np.column_stack([a,np.log(np.maximum(residual,1.e-10)/(d-2) if d>2 else rho),
                   np.log(np.maximum(1.e-10,eps/rho)),np.linalg.norm(c,axis=1)])
    elif mode=='compact':a=np.column_stack([amp,np.log(rho),np.minimum(lo,5.),np.minimum(hi,5.)])
    else:raise ValueError(mode)
    return dict(x=r,u=u,sigma=sigma,rho=rho,feature=a,aux=aux,c=c,lo=lo,hi=hi,mass=MASS/np.sqrt(rho))
def extract(y,eps,view='full',mode='basic'):
    return from_stats(*stats(y,view),eps,mode)
def plug(x,truncate=True):
    def mills(a):return np.exp(-.5*a*a-.5*np.log(2.*np.pi)-log_ndtr(a))
    rad=mills(x['lo'])-mills(x['hi']) if truncate else np.zeros_like(x['lo'])
    m=x['x']+x['sigma'][:,None]*x['u']*rad[:,None]
    s=x['c']-x['aux']*rad[:,None]
    return m,x['mass'][:,None]*invert(s,x['u'])
def targets(d,eps,rb=True):
    q=d['sm'] if rb else d['m']
    u=d['su'] if rb else d['u']
    return (q@V)/(L/2.),(u@V)/eps
def desired(x,target):
    m,r=target
    return np.column_stack([local(m-x['x'],x['u'])/x['sigma'][:,None],local(r,x['u'])/x['mass'][:,None]])
def from_output(x,v):
    return (x['x']+x['sigma'][:,None]*invert(v[:,:2],x['u']),
            x['mass'][:,None]*invert(v[:,2:],x['u']))
def transform(x,params):
    a=x['feature']-params['mean']
    return np.divide(a,params['std'],out=np.zeros_like(a),where=params['std']>0.)
def forward(x,model):
    h=transform(x,model)
    for j in (0,2,4):
        h=h@model[f'{j}.weight'].T+model[f'{j}.bias']
        if j<4:h=h*expit(h)
    if str(model['task'])=='factor':
        d=h[:,:2]
        r=x['c']*h[:,2:3]-x['aux']*h[:,3:4]
        return from_output(x,np.column_stack([d,r]))
    return from_output(x,h)
def fit(x,y,seed,steps=600,bs=128,width=32,task='direct'):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed);g=np.random.default_rng(seed)
    v=x['feature'];s=v.std(0)
    p=dict(mean=v.mean(0),std=np.where(s<1.e-7,0.,s),task=task)
    def as_t(a):return torch.tensor(a,dtype=torch.float32)
    a=as_t(transform(x,p));b=as_t(desired(x,y))
    c=as_t(x['c']);d=as_t(x['aux'])
    net=nn.Sequential(nn.Linear(a.shape[1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,4))
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
    def outputs(i):
        h=net(a[i])
        if task=='factor':
            return torch.cat([h[:,:2],c[i]*h[:,2:3]-d[i]*h[:,3:4]],dim=1)
        return h
    for i in torch.tensor(g.integers(0,len(a),size=(steps,bs))):
        opt.zero_grad(set_to_none=True)
        out=outputs(i)
        obj=(b[i]-out).square().mean()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step();sch.step()
    p.update({k:v.detach().numpy().copy() for k,v in net.state_dict().items()})
    with torch.no_grad():dt=outputs(slice(0,32)).numpy()
    tt={k:q[:32]for k,q in x.items()}
    f1=forward(tt,p);f2=from_output(tt,dt)
    p['error']=max(abs(a-b).max()/(1.+abs(b).max()) for a,b in zip(f1,f2))
    assert p['error']<1.e-5
    return p
def empty_truth(d,eps):
    return d['sm'],d['su']/eps
def efficiency(y,truth):
    var=even_dot(y,y);inner=even_dot(y,truth)
    return dict(v=var,d=inner,scale=inner/var,projected=inner**2/var,
                signed=np.sign(inner)*inner**2/var,mse_part=var-2*inner)
def verify():
    import torch
    torch.set_num_threads(1)
    dd=singletons(256,1154000000,.001,smoothed=True)
    yy=dd['y']
    err={}
    for view in ('full','frame','global'):
        x=extract(yy,.001,view)
        q,r=targets(dd,.001,True)
        a,b=from_output(x,desired(x,(q,r)))
        err[view]=max(abs(q-a).max(),abs(r-b).max())
        p=fit(x,(q,r),1154010000,steps=10)
        m,u=forward(x,p)
        j,k=forward(extract(-yy,.001,view),p)
        err['odd'+view]=max(abs(j+m).max(),abs(k+u).max())
    print(err,flush=True)
    assert max(err.values())<1.e-8
    record('five_net_check',err)
def study():
    import torch
    torch.set_num_threads(1)
    out=[]
    for j,eps in enumerate((.06,.00375,.000234375,.0000146484375,.00000091552734375)):
        s=1154100000+20000*j
        d=singletons(4096,s,eps,smoothed=True)
        h=singletons(8192,s+5000,eps,smoothed=True)
        truth=empty_truth(h,eps)
        x=extract(d['y'],eps)
        raw=targets(d,eps,False);rb=targets(d,eps,True)
        p,q=desired(x,raw),desired(x,rb)
        print('eps',eps,'rms',np.sqrt(np.mean(p[:,2:]**2)),np.sqrt(np.mean(q[:,2:]**2)),flush=True)
        models={}
        models['coeff_linear']=plug(extract(h['y'],eps),False)
        models['coeff_mills']=plug(extract(h['y'],eps))
        for name,view,task,mode,sm in [
            ('raw','full','direct','basic',False),('smooth','full','direct','basic',True),
            ('frame','frame','direct','basic',True),('global','global','direct','basic',True),
            ('coefficient','full','factor','compact',True),('rawcoef','full','factor','compact',False)]:
            model=fit(extract(d['y'],eps,view,mode),rb if sm else raw,s+1000,task=task)
            models[name]=forward(extract(h['y'],eps,view,mode),model)
            np.savez_compressed(ROOT/f'five_net_{name}_{j}.npz',**model)
        y=h['y'];f=blocks(y,eps)
        models['instant']=column(f['z']),column(f['u'])/eps
        for name,mu in models.items():
            out.append(dict(eps=eps,method=name,**efficiency(mu,truth),
                raw=np.mean(p[:,2:]**2),smooth=np.mean(q[:,2:]**2)))
        save('five_net_dev',out)
        print([(r['method'],round(float(r['signed']),2))for r in out if r['eps']==eps],flush=True)
if __name__=='__main__':verify();study()
