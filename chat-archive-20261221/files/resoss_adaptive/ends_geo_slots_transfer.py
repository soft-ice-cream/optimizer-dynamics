"""Cross-design nuisance regression from Gaussian score features.

The pilot model treats the DCT frame, drift centre, sensor centre and
response as fixed during differentiation. Its covariance and drift
coordinates are varied independently. The resulting derivatives are
observable features, not unbiased physical scores.
"""
from common import np,time,save,table,sys,ROOT
from math import sqrt,log,log1p,exp,tanh
from posterior_gate import AMP
from period_core import njit,draws
from period_bounded import simulate
from mixture_limit import V0,D0
from ends_audit_direct import INNER,OUTER
from ends_audit_local import frame
from ends_geo_slots import _logcosh
import ends_geo_slots_train as net
import ends_geo_slots_solver as solve

@njit
def scores(z,h,r,trend,w,sens,m,scaled=True):
    """Return 52 even inputs including two branches of seven derivatives.

    Coordinates for each branch: log noise variances, log diffusion
    powers, log clock power, and additive drift in .05 units.
    """
    n,J=z.shape[:2]
    f=np.zeros((n,52))
    for i in range(n):
        s=sens[i]
        radius=r[i]
        mu=.5*D0/radius-.1375*radius
        g=np.array([radius[0],m*radius[1]])
        for l in range(2):
            u=8*l
            f[i,u]=log(radius[l])
            f[i,u+1]=log(s[l])
            f[i,u+2]=log1p(w[0]*D0/s[l])
            f[i,u+3]=log1p(w[0]*V0*g[l]*g[l]/s[l])
            sd=sqrt(s[l]/(J+1.)+D0*w[0]/(J+1.))
            f[i,u+4]=min(5.,max(-5.,(radius[l]-INNER)/sd))
            f[i,u+5]=min(5.,max(-5.,(OUTER-radius[l])/sd))
            ur=ua=0.
            for j in range(J):
                a=s[l]+D0*w[j]
                ur+=h[i,j,l].real**2/a
                ua+=h[i,j,l].imag**2/(a+w[j]*V0*g[l]*g[l])
            f[i,u+6]=log1p(ur)
            f[i,u+7]=log1p(ua)
        logmass=np.zeros(2);odds=np.zeros(2)
        L=np.zeros(2);pulse=np.zeros(2)
        for k in range(2):
            jac=np.zeros(7);corr=np.zeros(7);info=np.zeros(7)
            for j in range(J):
                W=w[j]
                v=W*V0
                a=s[0]+W*D0;b=s[1]+W*D0
                A=a+v*g[0]**2;B=b+v*g[1]**2;C=k*v*g[0]*g[1]
                det=A*B-C*C
                G00=B/det;G11=A/det;G01=-C/det
                x=z[i,j,0].imag;y=z[i,j,1].imag
                q=h[i,j,0].imag;p=h[i,j,1].imag
                U0=G00*x+G01*y;U1=G11*y+G01*x
                V0i=G00*q+G01*p;V1i=G11*p+G01*q
                L[k]+=x*V0i+y*V1i
                logmass[k]-=.5*(log(det)+x*U0+y*U1)
                pulse[k]+=q*V0i+p*V1i
                for l in range(2):
                    gu=U0 if l==0 else U1
                    gv=V0i if l==0 else V1i
                    gj=G00 if l==0 else G11
                    t=a if l==0 else b
                    xx=z[i,j,l].real-mu[l]*trend[j]
                    hh=h[i,j,l].real
                    y0=xx/t;y1=hh/t
                    L[k]+=y0*hh
                    pulse[k]+=y1*hh
                    d=.5*(y0*y0+y1*y1-1./t+gu*gu+gv*gv-gj)
                    e=y0*y1+gu*gv
                    j0=.5*(1./(t*t)+gj*gj)
                    for ll in range(2):
                        scale=s[l] if ll==0 else D0*W
                        idx=l+2*ll
                        jac[idx]+=d*scale
                        corr[idx]+=e*scale
                        info[idx]+=j0*scale*scale
                    # Direct shift of the radial mean, not a derivative of
                    # the variance. The design vector is fixed at .05 trend.
                    dt=.05*trend[j]
                    jac[5+l]+=dt*y0;corr[5+l]+=dt*y1
                    info[5+l]+=dt*dt/t
                # Clock covariance derivative. In the independent branch
                # this is diagonal. In the common branch it has rank one.
                if k==1:
                    u=g[0]*U0+g[1]*U1
                    hh=g[0]*V0i+g[1]*V1i
                    norm=g[0]**2*G00+g[1]**2*G11+2.*g[0]*g[1]*G01
                    jac[4]+=.5*v*(u*u+hh*hh-norm)
                    corr[4]+=v*u*hh;info[4]+=.5*v*v*norm*norm
                else:
                    d0=g[0]**2*v;d1=g[1]**2*v
                    jac[4]+=.5*(d0*(U0*U0+V0i*V0i-G00)+d1*(U1*U1+V1i*V1i-G11))
                    corr[4]+=d0*U0*V0i+d1*U1*V1i
                    info[4]+=.5*((d0*G00)**2+(d1*G11)**2)
            t=tanh(L[k])
            for q in range(7):
                u=16+14*k+2*q
                f[i,u]=(jac[q]-t*corr[q])/(sqrt(1.+info[q])if scaled else 1.)
                f[i,u+1]=log1p(info[q])
            odds[k]=logmass[k]-.5*pulse[k]+_logcosh(L[k])
        f[i,44]=log1p(L[0]**2);f[i,45]=log1p(L[1]**2)
        f[i,46]=log1p(pulse[0]);f[i,47]=log1p(pulse[1])
        f[i,48]=min(20.,max(-20.,logmass[1]-logmass[0]))
        f[i,49]=min(20.,max(-20.,odds[1]-odds[0]))
        f[i,50]=1./(1.+exp(-f[i,49]))
        f[i,51]=log1p((L[0]-L[1])**2)
    return f

def features(args,m,kind):
    x=net.observed(args,m)
    if kind=='raw':return x
    if kind not in ('fish','flat'):raise KeyError(kind)
    z,h,r,trend,w=args[:5]
    x['features']=scores(z,h,x['r'],trend,w,x['s'],m,scaled=kind=='fish')
    return x

def data(design,n,seed,*,testing=False):
    """Only a testing request generates the conditional bridge."""
    m,K,c=design;tau=c/K
    d=draws(n,K,m,seed)
    if testing:
        import ends_geo_pf_smooth as bridge
        b=bridge.bank(d,m,tau,seed+1,sweeps=2,chunk=64)
        assert np.all(b['M']==1.)
        return dict(m=m,K=K,c=c,tau=tau,y=b['y'],hard=b['anchor_sign'],smooth=b['label'])
    sign=np.where(np.random.default_rng(seed+1).random(n)<.5,1.,-1.)
    y=simulate(d,m,AMP*sign,tau)[0]
    args=frame(y,m,tau)
    out={}
    for kind in ('raw','flat','fish'):
        x=features(args,m,kind)
        out[kind]=x['features']
        if kind=='raw':
            for method in ('mean','precision'):
                out[method]=net.targets(x,d,method)
    if any(not np.isfinite(z).all()for z in out.values()):raise ArithmeticError('Nonfinite inputs.')
    return out

def pool(items):
    return {k:np.concatenate([q[k]for q in items],axis=0)for k in items[0]}

def train(data,kind,seed,*,method='precision',steps=120,bs=128,width=24,lr=.004,wd=.12,reg=.015):
    """Same nuisance-regression loss and architecture as the single-case model."""
    import torch
    X=data[kind]
    T=data[method]
    w,body=net.initialize(X,seed,'net',width)
    w.update(method=method,frontend=kind)
    E=torch.tensor(net._standard(X,w),dtype=torch.float32)
    labels=torch.tensor(T,dtype=torch.float32)
    opt=torch.optim.AdamW(body.parameters(),lr=lr,weight_decay=wd)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    idx=np.random.default_rng(seed+1).integers(len(E),size=(steps,bs))
    for q in torch.as_tensor(idx):
        opt.zero_grad(set_to_none=True)
        pred=body(E[q])
        logt=5.*torch.tanh(pred[:,:4]/5.)
        y=labels[q]
        l1=(y[:,:4]*torch.expm1(-logt)+logt).sum(1)
        l2=.5*(y[:,7:]*(y[:,4:7]-pred[:,4:7])**2).sum(1)
        loss=(l1+.10*l2+.5*reg*(pred**2).sum(1)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(body.parameters(),2.)
        opt.step();sched.step()
    n=min(len(X),256)
    with torch.no_grad():check=body(E[:n]).numpy()
    net.extract(w,body,X[:n],check)
    return w

def deploy(y,m,tau,model):
    args=frame(y,m,tau)
    x=features(args,m,str(model['frontend']))
    nodes=net.predict(x,model)
    return solve.local(args,nodes,m,tau)

def pilot(p,m,tau,*,model,amp=AMP,law='square',**kwargs):
    """Observation-only nodes for an external nonlinear solver.

    Cross-task activation is for exploratory tests. The input derivative
    features use the endpoint likelihood at the supplied calibration.
    """
    from ends_geo_quadrature import _change
    from mixture_limit import spectrum
    z=p['z'];K=z.shape[1]+1
    h=_change(p,m,tau,amp)
    args=(z,h,p['average'],tau*np.sqrt(K)*spectrum(K)[1],p['w'])
    x=features(args,m,str(model['frontend']))
    return net.predict(x,model)
