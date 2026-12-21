"""Train the small node regressor through a rotating Gaussian likelihood.

Autodiff is used only for fitting. The production path is the existing
Numba scalar likelihood with learned Y-only nuisance nodes.
"""
from common import np
from math import sqrt,pi
from ends_audit_direct import INNER,OUTER,LO,HI
import ends_geo_slots_train as model

def _logmass(x,v):
    import torch
    sd=torch.sqrt(v)
    l=(INNER-x)/sd;u=(OUTER-x)/sd
    d=torch.where(l>=0.,1.,-1.)/sqrt(2.)
    # If l is negative, use the opposite tails for numerical stability.
    p=.5*torch.sign(d)*(torch.erfc(d*l)-torch.erfc(d*u))
    q=x*p+sd/sqrt(2.*pi)*(torch.exp(-.5*l*l)-torch.exp(-.5*u*u))
    return torch.log(torch.clamp(q,min=1.e-300))

def tensors(args,x):
    import torch
    z,h,r,trend,w,link,base,bias=args
    obs=dict(zx=z.real,zy=z.imag,hx=h.real,hy=h.imag,average=r,base=base,bias=bias)
    for k in ('D','s','gamma','V','r','A','B'):obs[k]=x[k]
    rows={k:torch.tensor(v,dtype=torch.double)for k,v in obs.items()}
    fixed=tuple(torch.tensor(v,dtype=torch.double)[None,:,None]for v in (trend,w,link))
    return rows,fixed

def parameters(x,w,out,method,pivot=2):
    import torch
    D=x['D'];s=x['s'];r=x['r']
    q=out.double()
    t=torch.exp(5.*torch.tanh(q[:,:4]/5.))
    a=w[0,0,0];b=w[0,min(pivot,w.shape[1]-1),0]
    if method=='precision':
        P=t[:,:2]*s/(x['A']*x['B'])
        Q=t[:,2:4]*D/(x['A']*x['B'])
        mult=(P+a*Q)*(P+b*Q)
        raw=Q/mult
        d=torch.clamp(raw,min=.055*.18,max=.22*.75)
        sig=torch.clamp(P/mult+b*(raw-d),min=LO*LO,max=HI*HI)
        force=.5*D/r-x['gamma']*r+.05*q[:,4:6]
        gamma=(.5*d/r-force)/r
    elif method=='mean':
        d=torch.clamp(D*t[:,2:4],min=.055*.18,max=.22*.75)
        sig=torch.clamp(s*t[:,:2],min=LO*LO,max=HI*HI)
        gamma=x['gamma']+.05*q[:,4:6]
    else:raise KeyError(method)
    gamma=torch.clamp(gamma,min=.055,max=.22)
    v=torch.clamp(x['V']+.8*q[:,6],min=.5**2,max=1.75**2)
    return d,sig,gamma,v

def half_logit(x,fixed,out,m,tau,method='precision',pivot=2):
    """Audited against ends_audit_direct._predict, M=1 and V=1."""
    import torch
    trend,w,link=fixed
    D,s,gamma,V=parameters(x,w,out,method,pivot)
    r=x['r']
    k=w.shape[1]+1
    var=s[:,None,:]+D[:,None,:]*w
    force=.5*D/r-gamma*r
    u=x['hx'];z=x['zx']-force[:,None,:]*trend
    p=x['average']-.5*tau*force-.5*x['bias']*s/r-D*(link*z/var).sum(1)
    shift=x['base']-D*(link*u/var).sum(1)
    a=s/k+tau*D/3.-D**2*(link*link/var).sum(1)
    rad=(u*z/var).sum((1,2))+.5*(_logmass(p-shift,a)-_logmass(p+shift,a)).sum(1)
    # Two angular channels with an independent or a common clock.
    p0=V*r[:,0]**2;p1=V*m*m*r[:,1]**2
    p2=V*m*r[:,0]*r[:,1]
    U=w[:,:,0]
    a=var[:,:,0];b=var[:,:,1]
    h=a+p0[:,None]*U;l=b+p1[:,None]*U
    det=a*b+(p0[:,None]*b+p1[:,None]*a)*U
    inv=-U*p2[:,None]/det
    r0=l/det;r1=h/det
    x0=x['zy'][:,:,0];x1=x['zy'][:,:,1]
    y0=x['hy'][:,:,0];y1=x['hy'][:,:,1]
    v0=x0/h;v1=x1/l
    j0=x0*r0+x1*inv;j1=x1*r1+x0*inv
    ind=(v0*y0+v1*y1).sum(1)
    both=(j0*y0+j1*y1).sum(1)
    adj=.5*(torch.log(h*l/det)-(j0-v0)*x0-(j1-v1)*x1
            -(r0-1./h)*y0**2-(r1-1./l)*y1**2-2.*inv*y0*y1).sum(1)
    ang=.5*(torch.logaddexp(ind,adj+both)-torch.logaddexp(-ind,adj-both))
    return rad+ang

def fit(x,data,args,m,tau,r,seed,*,method='precision',width=24,steps=96,bs=128,lr=.003,
        wd=.12,reg=.01,balance=.05,pivot=2):
    """Fit an endpoint score and optionally regularize by nuisance supervision."""
    import torch
    X=x['features']
    w,net=model.initialize(X,seed,'net',width)
    w.update(method=method,balance=balance)
    E=torch.tensor(model._standard(X,w),dtype=torch.float32)
    T=torch.tensor(model.targets(x,data,method),dtype=torch.float32)if balance else None
    target=torch.tensor(r,dtype=torch.double)
    rows,fixed=tensors(args,x)
    with torch.no_grad():
        base=half_logit(rows,fixed,torch.zeros((len(X),7)),m,tau,method,pivot)
        scale=torch.clamp(torch.mean(base**2),min=1.e-5,max=1.)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    ids=np.random.default_rng(seed+1).integers(len(X),size=(steps,bs))
    for q in torch.as_tensor(ids):
        opt.zero_grad(set_to_none=True)
        out=net(E[q])
        part={k:v[q]for k,v in rows.items()}
        f=half_logit(part,fixed,out,m,tau,method,pivot)
        loss=(torch.logaddexp(f,-f)-target[q]*f).mean()/scale
        loss=loss+.5*reg*(out**2).sum(1).mean()
        if balance:
            y=T[q]
            logt=5.*torch.tanh(out[:,:4]/5.)
            l1=(y[:,:4]*torch.expm1(-logt)+logt).sum(1)
            l2=.5*(y[:,7:]*(y[:,4:7]-out[:,4:7])**2).sum(1)
            loss=loss+balance*(l1+.10*l2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step();sched.step()
    n=min(len(X),256)
    with torch.no_grad():check=net(E[:n]).numpy()
    model.extract(w,net,X[:n],check)
    return w
