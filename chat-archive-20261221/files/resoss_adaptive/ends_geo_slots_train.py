"""Amortized conditional nuisance moments from the visible rotating frame.

Fit with simulated static variables, then pass only the measurement-derived
frame to the deployed network. Targets never contain the class sign.
The two scalar precision moments have a stable inverse map to D and S.
"""
from common import np
from math import sqrt,log,log1p,exp
from scipy.special import expit
from period_core import njit
from posterior_gate import AMP
from mixture_limit import D0,V0,spectrum
from ends_audit_direct import LO,HI,sensor_rule
from ends_geo_quadrature import _change
from ends_audit_local import frame
from ends_geo_slots import _logcosh

@njit
def _features(z,h,r,trend,w,sensor,m):
    n,J=z.shape[:2]
    out=np.zeros((n,52))
    for i in range(n):
        x=np.zeros((J,2))
        y=np.zeros((J,2))
        v=np.zeros((J,2))
        p=np.zeros((J,2))
        g0=g1=u0=u1=e=0.
        for l in range(2):
            r0=r[i,l];sig=sensor[i,l]
            speed=V0*r0*r0*(m*m if l else 1.)
            force=.5*D0/r0-.1375*r0
            q=20*l
            out[i,q]=log(r0);out[i,q+1]=log(sig)
            out[i,q+2]=log1p(D0*w[0]/sig)
            out[i,q+3]=log1p(speed*w[0]/sig)
            scores=scorec=refs=refc=0.
            for j in range(J):
                a=sig+w[j]*D0
                b=a+w[j]*speed
                s=z[i,j,l].real-trend[j]*force
                t=z[i,j,l].imag
                u=h[i,j,l].real
                k=h[i,j,l].imag
                X=s/sqrt(a);Y=t/sqrt(b)
                U=u/sqrt(a);K=k/sqrt(b)
                x[j,l]=X;y[j,l]=Y;v[j,l]=K
                p[j,l]=sqrt(w[j]*speed/b)
                # Endpoint-sign-even features. Radial/angular residual energies
                # and their sensitivity to each variance component.
                out[i,q+4]+=X*X
                out[i,q+5]+=Y*Y
                out[i,q+6]+=X*X*sig/a
                out[i,q+7]+=Y*Y*sig/b
                out[i,q+8]+=sig/a
                out[i,q+9]+=sig/b
                if j==0:
                    out[i,q+10]=X
                    out[i,q+11]=Y*Y
                if j<3:
                    out[i,q+12]+=X*X
                    out[i,q+13]+=Y*Y
                if j%2:
                    out[i,q+14]+=X*X
                    out[i,q+15]+=Y*Y
                scores+=X*U;scorec+=Y*K
                refs+=U*U;refc+=K*K
            g0+=scores+scorec;g1+=scores
            u0+=refs+refc;u1+=refs
            for j in (4,5,6,7,11,12,13,14,15):
                out[i,q+j]=log1p(out[i,q+j])
            out[i,q+16]=log1p(scores*scores)
            out[i,q+17]=log1p(scorec*scorec)
            out[i,q+18]=log1p(refs)
            out[i,q+19]=log1p(refc)
        for j in range(J):
            c=p[j,0]*p[j,1]
            f=1./(1.-c*c)
            s=y[j,0];t=y[j,1];u=v[j,0];k=v[j,1]
            a=(s-c*t)*f;b=(t-c*s)*f
            g1+=u*a+k*b
            u1+=(u*u+k*k-2.*u*k*c)*f
            e+=.5*(log(f)-s*(a-s)-t*(b-t))
            out[i,40]+=s*t
            out[i,41]+=s*t*c
            out[i,42]+=(s-t)**2*f
            out[i,43]+=c
            if j==0:out[i,44]=s*t
            if j<3:out[i,45]+=s*t
        out[i,42]=log1p(out[i,42])
        out[i,46]=min(20.,max(-20.,e))
        out[i,47]=min(20.,max(-20.,e+.5*(u0-u1)+_logcosh(g1)-_logcosh(g0)))
        out[i,48]=log1p(g0*g0);out[i,49]=log1p(g1*g1)
        out[i,50]=log1p(u0);out[i,51]=log1p(u1)
    return out

def prepare(z,h,r,trend,w,m,*,pivot=2,slot=None,speed=None):
    rho=np.clip(r,.2,1.7)
    n=len(z)
    raw=sensor_rule(z,rho,w,m,0)[0][:,:,0]
    if slot is None:
        D=np.full((n,2),D0);gamma=np.full_like(D,.1375)
        s=raw;V=np.full(n,V0)
    else:
        if slot.shape!=(n,2,1,4)or speed.shape!=(n,1):raise ValueError('Need one reference node.')
        D,gamma,s=slot[:,:,0,:3].transpose(2,0,1);V=speed[:,0]
    a=w[0];b=w[min(len(w)-1,pivot)]
    A=s+a*D;B=s+b*D
    X=_features(z,h,rho,trend,w,raw,m)
    if slot is not None:
        X=np.column_stack([X,np.log(D/D0),np.log(s/raw),np.log(V/V0)])
    reg=np.sqrt(A[:,0]*A[:,1])/(rho[:,0]*rho[:,1]*m*a)
    return dict(features=X,D=D,s=s,gamma=gamma,V=V,r=rho,a=a,b=b,A=A,B=B,reg=reg)

def observed(args,m,*,baseline=False,law='binary',pivot=2,**options):
    ref={}
    if baseline:
        from ends_geo_slots import from_frame
        slot,speed,_=from_frame(*args[:5],m,law=law,pivot=pivot,**options)
        ref=dict(slot=slot,speed=speed)
    return prepare(*args[:5],m,pivot=pivot,**ref)

def targets(x,d,method='precision'):
    """Positive P,Q regression targets with ancillary drift and clock labels."""
    D=d[2]*d[3];gamma=d[3];s=d[6]**2;V=d[5][:,0]**2
    r=x['r'];a=x['a'];b=x['b']
    A=s+a*D;B=s+b*D
    t=(x['A']/A)*(x['B']/B)
    mu=.5*D/r-r*gamma
    base=.5*x['D']/r-r*x['gamma']
    v=(V-x['V'])/.8
    if method=='precision':
        u=s/x['s']*t;z=D/x['D']*t
        shift=(mu-base)/.05
        w=x['A']/A
        h=(x['reg']+x['V'])/(x['reg']+V)
    elif method=='mean':
        u=s/x['s'];z=D/x['D']
        shift=(gamma-x['gamma'])/.05
        w=np.ones_like(D);h=np.ones_like(V)
    else:raise KeyError(method)
    return np.column_stack([u,z,shift,v,w,h])

def reconstruct(x,out,method='precision',strength=1.):
    """Recover one physical approximation per channel. No true inputs."""
    a=x['a'];b=x['b'];r=x['r'];s=x['s'];D=x['D']
    q=out*strength
    t=np.exp(5.*np.tanh(q[:,:4]/5.))
    if method=='precision':
        P=t[:,:2]*s/(x['A']*x['B'])
        Q=t[:,2:4]*D/(x['A']*x['B'])
        mult=(P+a*Q)*(P+b*Q)
        raw=Q/mult
        d=np.clip(raw,.055*.18,.22*.75)
        sig=np.clip(P/mult+b*(raw-d),LO*LO,HI*HI)
        force=.5*D/r-x['gamma']*r+.05*q[:,4:6]
        gamma=(.5*d/r-force)/r
    elif method=='mean':
        d=np.clip(D*t[:,2:4],.055*.18,.22*.75)
        sig=np.clip(s*t[:,:2],LO*LO,HI*HI)
        gamma=x['gamma']+.05*q[:,4:6]
    else:raise KeyError(method)
    gamma=np.clip(gamma,.055,.22)
    v=np.clip(x['V']+.8*q[:,6],.5**2,1.75**2)
    slot=np.stack([d,gamma,sig,np.zeros_like(d)],axis=2)[:,:,None,:]
    return slot,v[:,None],np.zeros((len(v),1))

def _standard(X,model):
    return np.clip((X-model['mean'])/model['sd'],-5.,5.)

def inference(X,model):
    e=_standard(X,model)
    if model['kind']=='ridge':
        v=e@model['weight']+model['offset']
        s=np.log(np.maximum(.12,v[:,:4]+1.))
        v[:,:4]=5.*np.arctanh(np.clip(s/5.,-.95,.95))
        return v
    for j in (1,2):
        e=e@model['w'+str(j)]+model['b'+str(j)]
        e=e*expit(e)
    return e@model['w3']+model['b3']

def _ridge(X,T,reg):
    A=np.column_stack([X,np.ones(len(X))])
    y=T[:,:7].copy();y[:,:4]-=1.
    slopes=[]
    penalty=np.eye(A.shape[1])*reg*len(A)
    penalty[-1,-1]=1.e-10
    for k in range(7):
        v=np.ones(len(A))if k<4 else T[:,k+3]
        d=A.T*v
        slopes.append(np.linalg.solve(d@A+penalty,d@y[:,k]))
    beta=np.array(slopes).T
    return dict(weight=beta[:-1],offset=beta[-1])

def initialize(X,seed,kind='net',width=24):
    model=dict(kind=kind,seed=int(seed),mean=X.mean(0),sd=np.maximum(1.e-6,X.std(0)))
    if kind=='ridge':return model,None
    import torch
    from torch import nn
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(X.shape[1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                      nn.Linear(width,7))
    nn.init.zeros_(net[4].weight);nn.init.zeros_(net[4].bias)
    return model,net

def extract(model,net,X,check):
    for j,i in enumerate((0,2,4),1):
        model['w'+str(j)]=net[i].weight.detach().numpy().T.copy()
        model['b'+str(j)]=net[i].bias.detach().numpy().copy()
    pred=inference(X,model)
    model['export']=float(np.max(abs(pred-check)/(1.+abs(check))))
    if not model['export']<1.e-5:raise ArithmeticError('Network export mismatch.')

def fit(x,d,seed,*,method='precision',kind='net',width=24,steps=120,bs=128,lr=.004,
        wd=.12,reg=.015,linear_reg=.12):
    X=x['features']
    T=targets(x,d,method)
    model,net=initialize(X,seed,kind,width)
    model.update(method=method)
    A=_standard(X,model)
    if kind=='ridge':
        model.update(**_ridge(A,T,linear_reg))
        return model
    import torch
    if kind!='net':raise KeyError(kind)
    E=torch.tensor(A,dtype=torch.float32)
    B=torch.tensor(T,dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    ids=np.random.default_rng(seed+1).integers(len(A),size=(steps,bs))
    for q in torch.as_tensor(ids):
        opt.zero_grad(set_to_none=True)
        pred=net(E[q])
        logt=5.*torch.tanh(pred[:,:4]/5.)
        # Positive mean quasi-likelihood and weighted conditional means.
        y=B[q]
        l1=(y[:,:4]*torch.expm1(-logt)+logt).sum(1)
        l2=.5*(y[:,7:]*(y[:,4:7]-pred[:,4:7])**2).sum(1)
        loss=(l1+.10*l2+.5*reg*(pred**2).sum(1)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step();sched.step()
    k=min(256,len(X))
    with torch.no_grad():check=net(E[:k]).numpy()
    extract(model,net,X[:k],check)
    return model

def predict(x,model,*,strength=1.):
    return reconstruct(x,inference(x['features'],model),model['method'],strength=strength)

def from_pilot(p,m,tau,*,model,amp=AMP,law='square',baseline=False,strength=1.,**options):
    z=p['z'];K=z.shape[1]+1
    hh=_change(p,m,tau,amp)
    args=(z,hh,p['average'],tau*np.sqrt(K)*spectrum(K)[1],p['w'])
    x=observed(args,m,baseline=baseline,law=law,**options)
    return predict(x,model,strength=strength)

def solve(y,m,tau,model,*,amp=AMP,baseline=False,law='binary',strength=1.,**options):
    from ends_geo_slots_solver import local
    args=frame(y,m,tau,amp=amp)
    x=observed(args,m,baseline=baseline,law=law,**options)
    fit=predict(x,model,strength=strength)
    return local(args,fit,m,tau)

def load(file):
    with np.load(file,allow_pickle=False)as d:
        return {k:v.item()if v.ndim==0 else v for k,v in d.items()}
