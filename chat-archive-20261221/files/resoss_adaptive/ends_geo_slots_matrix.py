"""Structured matrix moment regression for the conditional angular precision.

The deployed input consists of the measured DCT frame, a fixed cheap
reference and known design. Regressing the transformed hidden moments is
exact in the stated frozen experiment at the population optimum. The
finite physical experiment needs a separate test, including calibration.
"""
from common import np
from mixture_limit import D0,V0
from ends_audit_direct import sensor_rule
from ends_audit_local import frame
import ends_geo_slots_train as net
import ends_geo_slots_tensor as tensor
from ends_geo_slots_diff import _logmass

def _mat(x):
    return x[:,[0,1,1,2]].reshape(-1,2,2)

def _triple(x):
    return x[:,[0,0,1],[0,1,1]]

def setup(args,m,tau,*,assist=False,anchor=2,weight=True):
    x=net.observed(args,m,baseline=assist,pivot=anchor)
    slot=np.stack([x['D'],x['gamma'],x['s'],np.zeros_like(x['D'])],axis=2)[:,:,None,:]
    f=slot,x['V'][:,None],np.zeros((len(slot),1))
    p,r=tensor.project(args,m,tau,fit=f,anchor=anchor,weight=weight)
    approx=tensor.read(args,tau,p,anchor=anchor,weight=weight)[:,1]
    angular=np.stack([_mat(p[:,4:7]),_mat(p[:,7:10])],axis=1)
    L=np.linalg.cholesky(angular)
    a=x['a'];b=x['b']
    drift=p[:,12:14]/(p[:,:2]+b*p[:,2:4])
    z=dict(x=x,p=p,anchor=anchor,weighted=weight,base=r,approx=approx,
           angular=L,drift=drift,tau=tau,m=m)
    z['features']=np.column_stack([x['features'],np.log(p[:,10]),r*r])
    return z

def supervision(ctx,T,*,normalized=False):
    """Regression labels in normalized coordinates, no dependence on true sign."""
    P=ctx['p'];w=ctx['x']['b']
    R=np.linalg.inv(ctx['angular'])
    angular=np.stack([_mat(T[:,4:7]),_mat(T[:,7:10])],axis=1)
    U=R@angular@np.swapaxes(R,-1,-2)
    g=T[:,:2]+w*T[:,2:4]
    ratio=g/(P[:,:2]+w*P[:,2:4])
    drift=T[:,12:14]/g
    out=np.column_stack([T[:,:4]/P[:,:4],_triple(U[:,0]),_triple(U[:,1]),
                        T[:,10]/P[:,10],(drift-ctx['drift'])/.05,ratio])
    if normalized:
        # Normalize the target and reference measures separately. The
        # weighted regression below recovers E[kappa P_raw]/E[kappa].
        out[:,:10]*=(P[:,10]/T[:,10])[:,None]
    return out

def _angles(z):
    a=np.exp(z[:,0]);c=np.exp(z[:,2])
    return _mat(np.column_stack([a,np.sqrt(a*c)*np.tanh(z[:,1]),c]))

def moments(ctx,out,*,normalized=False):
    base=ctx['p']
    q=4.*np.tanh(out/4.)
    est=base.copy()
    est[:,:4]*=np.exp(q[:,:4])
    for j,k in enumerate((4,7)):
        L=ctx['angular'][:,j]
        est[:,k:k+3]=_triple(L@_angles(q[:,k:k+3])@np.swapaxes(L,-1,-2))
    if ctx['weighted']:est[:,10]*=np.exp(q[:,10])
    if normalized:
        est[:,10]=np.minimum(est[:,10],1.)
        est[:,:10]*=(est[:,10]/base[:,10])[:,None]
    mu=ctx['drift']+.05*q[:,11:13]
    est[:,12:14]=mu*(est[:,:2]+ctx['x']['b']*est[:,2:4])
    return est

def guard(reference,delta,limit=.8,cushion=.08):
    """Limit a probability residual in log odds near saturated classes."""
    base=np.arctanh(np.clip(reference,-1.+1.e-9,1.-1.e-9))
    scale=1.+cushion-reference*reference
    return base+limit*np.tanh(delta/(limit*scale))

def read(ctx,args,out,*,direct=False,limit=.8,cushion=.08,normalized=False):
    p=moments(ctx,out,normalized=normalized)
    q=tensor.read(args,ctx['tau'],p,anchor=ctx['anchor'],weight=ctx['weighted'])[:,1]
    if direct:return np.arctanh(np.clip(q,-.998,.998))
    return guard(ctx['base'],q-ctx['approx'],limit,cushion)

def _prediction(X,w):
    from scipy.special import expit
    h=net._standard(X,w)
    for i in (1,2):
        y=h@w['w'+str(i)]+w['b'+str(i)]
        h=y*expit(y)
    return h@w['w3']+w['b3']

def predict(y,m,tau,w,**kw):
    args=frame(y,m,tau)
    ctx=setup(args,m,tau,assist=bool(w['assist']),weight=bool(w['weighted']),anchor=int(w['anchor']))
    return read(ctx,args,_prediction(ctx['features'],w),normalized=bool(w.get('normalized',0)),**kw)

def _angular_loss(z,T):
    import torch
    u=z[:,0];v=z[:,1];w=z[:,2]
    rho=torch.tanh(v)
    t=1.-rho*rho
    tr=T[:,0]*torch.exp(-u)+T[:,2]*torch.exp(-w)
    cross=2.*rho*T[:,1]*torch.exp(-.5*(u+w))
    return (tr-cross)/t+u+w+torch.log(t)

def _loss(q,y,aux=None):
    import torch
    a=q[:,:4];b=q[:,10]
    loss=(y[:,:4]*torch.expm1(-a)+a).sum(1)
    for j in (4,7):loss+=_angular_loss(q[:,j:j+3],y[:,j:j+3])
    drift=.05*(y[:,13:15]*(y[:,11:13]-q[:,11:13])**2).sum(1)
    if aux is None:return (loss+.5*(y[:,10]*torch.expm1(-b)+b)+drift).mean()
    weight,alpha,reference=aux.T
    z=reference*torch.exp(b)
    return (weight*(alpha*loss+drift+(z-alpha)**2)).mean()

def _angular(q,L):
    """Whitened SPD parameters -> angular matrix in upper triangle order."""
    import torch
    a=torch.exp(q[:,0]);c=torch.exp(q[:,2])
    b=torch.sqrt(a*c)*torch.tanh(q[:,1])
    x=L[:,0,0];y=L[:,1,0];z=L[:,1,1]
    return torch.stack([x*x*a,x*(y*a+z*b),y*y*a+z*z*c+2.*y*z*b],dim=1)

def _physical_args(ctx,args):
    import torch
    z,h,r,trend,w,link,base,bias=args
    rows=dict(x=z.real,y=z.imag,u=h.real,v=h.imag,r=r,r0=ctx['x']['r'],
              base=base,bias=bias,p=ctx['p'],drift=ctx['drift'],angular=ctx['angular'],
              ref=ctx['base'],approx=ctx['approx'])
    vals={k:torch.tensor(v,dtype=torch.double)for k,v in rows.items()}
    fixed=tuple(torch.tensor(v,dtype=torch.double)[None,:,None]for v in (trend,w,link))
    return vals,fixed

def _physical(o,fixed,q,tau,anchor,weight,limit=.8,cushion=.08,normalized=False):
    import torch
    trend,w,link=fixed
    q=q.double()
    a=w[0,0,0];b=w[0,anchor,0]
    t=o['p']
    T=t[:,10]*torch.exp(q[:,10])if weight else t[:,10]
    P=t[:,:2]*torch.exp(q[:,:2]);Q=t[:,2:4]*torch.exp(q[:,2:4])
    if normalized:
        T=torch.clamp(T,max=1.)
        factor=(T/t[:,10])[:,None]
        P=P*factor;Q=Q*factor
    k=(P+a*Q)*(P+b*Q)
    var=(P[:,None,:]+w*Q[:,None,:])/k[:,None,:]
    rad=(o['x']*o['u']/var).sum((1,2))
    # Use the effective radial state to approximate nonlinear prior terms.
    s=P*T[:,None]/k;D=Q*T[:,None]/k
    mu=o['drift']+.05*q[:,11:13]
    d=D[:,None,:]*link
    A=s[:,None,:]+w*D[:,None,:]
    x=o['r']-.5*tau*mu-.5*o['bias']*s/o['r0']-(d*(o['x']-mu[:,None,:]*trend)/A).sum(1)
    z=o['base']-(d*o['u']/A).sum(1)
    e=s/(1+w.shape[1])+tau*D/3.-(d*d/A).sum(1)
    f=-mu*(trend*o['u']/A).sum(1)+.5*(_logmass(x-z,e)-_logmass(x+z,e))
    rad=rad+T*f.sum(1)
    # Angular G(w)=(P+aQ)(P+wQ)^-1(P+bQ).
    U=_angular(q[:,4:7],o['angular'][:,0])
    V=_angular(q[:,7:10],o['angular'][:,1])
    if normalized:U=U*factor;V=V*factor
    x=o['y'];y=o['v']
    A=(U+a*V)[:,None];B=(U+b*V)[:,None]
    tx=A[:,:,0]*x[:,:,0]+A[:,:,1]*x[:,:,1]
    ty=A[:,:,1]*x[:,:,0]+A[:,:,2]*x[:,:,1]
    ux=B[:,:,0]*y[:,:,0]+B[:,:,1]*y[:,:,1]
    uy=B[:,:,1]*y[:,:,0]+B[:,:,2]*y[:,:,1]
    C=U[:,None]+w*V[:,None]
    aa=C[:,:,0];ab=C[:,:,1];bb=C[:,:,2]
    ang=((tx*(bb*ux-ab*uy)+ty*(aa*uy-ab*ux))/(aa*bb-ab*ab)).sum(1)
    val=rad+ang
    if not weight:val=torch.tanh(val)
    ref=o['ref'];base=torch.atanh(torch.clamp(ref,-1.+1.e-9,1.-1.e-9))
    return base+limit*torch.tanh((val-o['approx'])/(limit*(1.+cushion-ref*ref)))

def train(ctx,args,T,seed,*,teacher=None,assist=False,balance=.02,steps=120,width=24,
          lr=.004,bs=128,wd=.12,reg=.012,normalized=False):
    """Regress positive latent moments, optionally fitting a joint endpoint loss."""
    import torch
    from torch import nn
    X=ctx['features']
    w,_=net.initialize(X,seed,'ridge')
    w.update(kind='matrix',assist=int(assist),weighted=int(ctx['weighted']),anchor=ctx['anchor'],
             normalized=int(normalized))
    torch.manual_seed(seed)
    body=nn.Sequential(nn.Linear(X.shape[1],width),nn.SiLU(),
                       nn.Linear(width,width),nn.SiLU(),nn.Linear(width,13))
    nn.init.zeros_(body[-1].weight);nn.init.zeros_(body[-1].bias)
    E=torch.tensor(net._standard(X,w),dtype=torch.float32)
    if T is not None:
        truth=torch.tensor(supervision(ctx,T,normalized=normalized),dtype=torch.float32)
        if normalized:
            from mixture_limit import spectrum
            z=args[0]
            d=abs(spectrum(z.shape[1]+1)[1])
            wt=1.+(np.linalg.norm(z,axis=2)@d)**2
            aux=torch.tensor(np.column_stack([wt,T[:,10],ctx['p'][:,10]]),dtype=torch.float32)
    if teacher is not None:
        target=torch.tensor(teacher,dtype=torch.double)
        rows,fixed=_physical_args(ctx,args)
        base=np.arctanh(np.clip(ctx['base'],-1.+1.e-9,1.-1.e-9))
        scale=float(np.clip(np.mean(base**2),1.e-5,1.))
    elif T is None:raise ValueError('Missing both targets.')
    opt=torch.optim.AdamW(body.parameters(),lr=lr,weight_decay=wd)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    ids=np.random.default_rng(seed+1).integers(len(X),size=(steps,bs))
    for idx in torch.as_tensor(ids):
        opt.zero_grad(set_to_none=True)
        out=body(E[idx])
        q=4.*torch.tanh(out/4.)
        loss=.5*reg*(out**2).sum(1).mean()
        if T is not None:
            loss+=_loss(q,truth[idx],aux[idx]if normalized else None)*(1. if teacher is None else balance)
        if teacher is not None:
            subset={k:v[idx]for k,v in rows.items()}
            f=_physical(subset,fixed,q,ctx['tau'],ctx['anchor'],ctx['weighted'],normalized=normalized)
            loss=loss+(torch.logaddexp(f,-f)-target[idx]*f).mean()/scale
        loss.backward()
        torch.nn.utils.clip_grad_norm_(body.parameters(),2.)
        opt.step();sched.step()
    n=min(len(X),256)
    with torch.no_grad():check=body(E[:n]).numpy()
    net.extract(w,body,X[:n],check)
    return w
