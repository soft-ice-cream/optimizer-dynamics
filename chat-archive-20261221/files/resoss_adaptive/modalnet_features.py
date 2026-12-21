"""Whitened DCT slope channels for the two slow actions and resonant angles.
All derivatives used in the physical training loss are exact forward JVPs.
"""
from common import *
from period_store import load,dump
import torch
from torch import nn
from functools import lru_cache
torch.set_num_threads(1)
AMP=.8; D0=.465*.1375; VEL=(.5**2+.5*1.75+1.75**2)/3.
REAL=torch.float64
MODES=16
def device_of():
    return 'cuda'if torch.cuda.is_available()else 'cpu'
def tor(x,device='cpu'):
    return torch.as_tensor(x,device=device)
@lru_cache(None)
def spectral(K,device):
    n=torch.arange(1,min(MODES+1,K),dtype=REAL,device=device)
    grid=torch.arange(K,dtype=REAL,device=device)
    u=.5*torch.pi*n/K
    a=1./(4.*K*K*torch.sin(u)**2)
    d=-2.*np.sqrt(2.)*a*torch.cos(u)*(n%2)
    F=np.sqrt(2./K)*torch.cos(n[:,None]*torch.pi*(grid+.5)/K)
    return F,a,d
def project(z):
    F,_,_=spectral(z.shape[1],z.device)
    return torch.complex(F@z.real,F@z.imag)
def vec(r,i):
    return torch.cat([r,i],-1)
def dot(x,y):
    return torch.sum(x*y,-1)
def stack(*x):
    return torch.stack(x,-1)
def estimator(y,la,style='diff'):
    if style=='diff':s=torch.diff(y,dim=1).abs().square().mean(1)*.25
    elif style=='radial':
        s=.5*torch.diff(y.abs(),dim=1).square().mean(1)-D0*la/(3.*y.shape[1]**2)
    elif style=='balanced':
        p=.5*torch.diff(y.abs(),dim=1).square().mean(1)-D0*la/(3.*y.shape[1]**2)
        q=torch.diff(y,dim=1).abs().square().mean(1)*.25
        s=.65*p+.35*q
    else:raise ValueError(style)
    return torch.clamp(s,.018**2,.16**2)
def angle(x):
    return x/torch.clamp(x.abs(),min=.3)
def coordinates(x,z,m):
    u=angle(x)
    response=1j*2.**(-.5*(m+1))*stack(m*x[:,0].conj()**(m-1)*x[:,1],x[:,0]**m)
    r=x.abs()
    speed=stack(r[:,0],m*r[:,1])
    z=z*u.conj()[:,None,:]
    response=response*u.conj()
    psi=u[:,1]*u[:,0].conj()**m
    return z,response,r,speed,psi
def whitening(R,x,z,s,m,la,context,K,*,dyn=None,instant=True):
    """x is estimated only from data for the student. For the control, x is the
    initial state and z is a centered Gaussian DCT computed from the same kicks.
    """
    _,a,d=spectral(K,x.device)
    h=la*(a if instant else a-1./(6.*K*K))[None,:,None]
    z,v,r,speed,psi=coordinates(x,z,m)
    vr=s[:,None,:]+D0*h
    vl=vr+h*VEL*speed[:,None,:].square()
    off=.5*h[...,0]*VEL*speed[:,None,0]*speed[:,None,1]
    slope=off/vl[...,0]
    denom=vl[...,1]-off*slope
    scale=stack(vr[...,0],vr[...,1],vl[...,0],denom)
    def transform(q):
        return stack(q.real[...,0],q.real[...,1],q.imag[...,0],q.imag[...,1]-slope*q.imag[...,0])
    w=transform(z)
    f=v[:,None,:]*d[None,:,None] if R is None else R
    l=(AMP/3.)*transform(f)
    weight=l/scale
    phi=(weight*w).sum(1)
    info=(weight*l).sum(1)
    phase2=psi*psi
    inputs=[(r-1.)/.35,.6*torch.log(s/.07**2),stack(phase2.real,phase2.imag),
            torch.log1p(2.*info)]
    if context in ('even','rich'):
        # Even frequencies have zero linear-drift coefficients. For their
        # conditional covariance adjust for the actual thermal and clock draws.
        even=w[:,1::2]/torch.sqrt(scale[:,1::2])
        a0=z[:,1::2].imag/torch.sqrt(vl[:,1::2])
        cross=a0[...,0]*a0[...,1]
        energy=even.square()
        e=(energy.mean(1)+.2).log()
        start=(energy[:,0]+.2).log()
        inputs.extend([e,start,stack(cross[:,0].tanh(),cross.mean(1).tanh())])
    if context=='rich':
        # These additional features are observed only. A control using them
        # must omit their derivative in its conditional mean or use a fresh draw.
        ratio=(z.imag.square()/vl).mean(1)
        inputs.extend([torch.log(.2+ratio),torch.asinh(phi)])
    c=torch.cat(inputs,dim=1)
    if dyn is None:return phi,c
    if not instant or R is not None:raise ValueError('Only the endpoint law is the exact control')
    if context=='static':
        # Conditional on x and sensor variance but integrating hidden parameters.
        return phi,c,info,info
    if context!='even':raise ValueError('Condition only on independent proxy coordinates.')
    D,nu,shared=dyn
    # Conditional E[phi_i * sum phi_j] given the even proxy and physical scales.
    ka=nu*r
    q=s[:,None,:]+D[:,None,:]*h
    va=q+h*ka[:,None,:].square()
    cov=h[...,0]*shared[:,None]*ka[:,None,0]*ka[:,None,1]
    u=va[...,0]
    v2=va[...,1]-2*slope*cov+slope*slope*u
    cross=cov-slope*u
    vaa=stack(q[...,0],q[...,1],u,v2)
    energy=(weight.square()*vaa).sum(1)
    extra=(weight[...,2]*weight[...,3]*cross).sum(1)
    moment=energy+stack(extra*0.,extra*0.,extra,extra)
    return phi,c,info,moment
def observation(y,m,la,context='static',style='diff',instant=True):
    K=y.shape[1]
    s=estimator(y,la,style)
    x=y.mean(1)
    x=x/torch.clamp(abs(x)/1.6,min=1.)
    z=project(y-x[:,None,:])
    return whitening(None,x,z,s,m,la,context,K,instant=instant)
def control(x,proxy,s,D,nu,com,t,m,la,context):
    k=proxy.shape[1]
    p,c,info,M=whitening(None,x,project(proxy),s,m,la,context,k,dyn=(D,nu,com))
    # Gradient, in coefficient space, minus its conditional expectation.
    g=p*p.sum(1,keepdim=True)-M-(1.5*(1.-t.square())-1.)[:,None]*info
    return c,g,p,info,M
def features(d,device='cpu',context='static',style='diff',instant=True,train=True,more=False):
    K,m,la=int(d['K']),int(d['m']),float(d['la'])
    q=lambda k:tor(d[k],device)
    y=q('y');t=q('t');b=la/np.sqrt(K)
    fn=lambda v:observation(v,m,la,context,style,instant)
    a,h=fn(q('ant'))
    v=dict(a=a,h=h,t=t)
    if train:
        (p,c),(dp,dc)=torch.func.jvp(fn,(y,),(q('dy')/b,))
        z,w,pp,I,M=control(q('x'),q('proxy'),q('V'),q('D'),q('v'),q('shared'),t,m,la,context)
        v.update(dp=dp,dc=dc,z=z,w=w,rb=q('rb'))
        v.update(I=I,P=pp*pp.sum(1,keepdim=True)-M)
        if more:v.update(pp=pp,M=M)
    else:
        p,c=fn(y)
    v.update(p=p,c=c)
    return v
def check(device='cpu'):
    from modalnet_data import PILOT,pilot_path
    rows=[]
    for j,(K,m,la) in enumerate(PILOT):
        if not pilot_path(j).exists():continue
        d=load(pilot_path(j))['train']
        d={k:x[:128]if x.ndim else x for k,x in d.items()}
        y=tor(d['y'],device);dy=tor(d['dy'],device)/(la/np.sqrt(K))
        for ctx,style in [('static','diff'),('even','balanced')]:
            v=features(d,device,ctx,style)
            eps=2.e-6
            fn=lambda y:observation(y,m,la,ctx,style)
            p,c=fn(y+eps*dy);q,a=fn(y-eps*dy)
            errors=[((e-f)/(2*eps)-g).abs().max().item()for e,f,g in ((p,q,v['dp']),(c,a,v['dc']))]
            z=y.clone();z[:,:,1]*=-1.
            anti,ev=fn(z)
            parity=max((anti+v['p']).abs().max().item(),(ev-v['c']).abs().max().item())
            F,aa,b=spectral(K,y.device)
            T=torch.arange(K,device=y.device,dtype=REAL)
            r=F@torch.minimum(T[:,None],T)@F.T/(K*K)
            cov=(r-torch.diag(aa)).abs().max().item()
            vel=(F@T/K**1.5-b).abs().max().item()
            rows.append(dict(i=j,K=K,m=m,la=la,context=ctx,style=style,jvp=max(errors),parity=parity,cov=cov,drift=vel))
            assert max(parity,cov,vel)<1.e-10 and max(errors)<3.e-5,(j,errors,parity,cov,vel)
    print(len(rows),max(r['jvp']for r in rows),max(r['cov']for r in rows))
    save('modalnet_features_check',rows)
if __name__=='__main__':check(*sys.argv[1:])
