"""Fixed-design transition ERM for the phase likelihood audit.

Natural coordinates (v, q) encode C^{-1}=I-S^{-1}(q), C^{-1}mu=v.
The optional normal subspace has dimension three in observation space and
nine in parameter space. All corrections are centered for fixed parameters.
"""
from common import np
from scipy.linalg import null_space
from scipy.special import logsumexp
from period_core import njit,S
from coframe_system import phasor,stack,unstack,draws,physical,Spec
from coframe_harmonic import _phase
from phaseop import (fast_curve,clock_std,columns,mean_factors)
from phaseop_tangent import _micro
from gramaudit_phase_fast import design
from math import exp,log
from functools import lru_cache

INIT=np.array([[1.05+.2j,.9-.3j]])
GAIN=np.array([[.8,-.65]])
SQ=np.sqrt(2.)
RADIUS=.28


@lru_cache(None)
def layout(p):
    i,j=np.triu_indices(p,1)
    cols=np.arange(len(i))+p
    mat=np.zeros((len(cols)+p,p,p))
    mat[np.arange(p),np.arange(p),np.arange(p)]=SQ
    mat[cols,i,j]=mat[cols,j,i]=1.
    # A = -S^{-1}(q).
    return i,j,-mat


def encode(y,Y):
    i,j,_=layout(y.shape[-1])
    return np.concatenate([y,np.diagonal(Y,axis1=-1,axis2=-2)/SQ,Y[...,i,j]],axis=-1)


def decode(theta,p):
    return theta[:p],np.einsum('k,kij->ij',theta[p:],layout(p)[2])


def features(y):
    p=y.shape[1]
    i,j,_=layout(p)
    return np.column_stack([y,(y*y-1.)/SQ,y[:,i]*y[:,j]])


def normalization(theta,p):
    """Cumulant, mean and covariance of the Gaussian sufficient statistics."""
    v,A=decode(theta,p)
    P=np.eye(p)+A
    G=np.linalg.inv(P)
    u=G@v
    value=.5*(np.trace(A)-np.linalg.slogdet(P)[1]+v@u)
    grad=encode(u,G+np.outer(u,u)-np.eye(p))
    Q=layout(p)[2]
    dG=np.zeros((len(theta),p,p))
    dG[p:]=-G@Q@G
    du=dG@v
    du[:p]+=G
    H=encode(du,dG+du[:,:,None]*u+u[None,:,None]*du[:,None,:])
    return value,grad,.5*(H+H.T)


def setup(K,scenario):
    heat=np.sqrt(2./K)
    nu={'none':0.,'finite':.05*heat,'strong':1.,'normal':1.}[scenario]
    d=Spec(m=3,tau=.48,K=K,heat=heat,nu=nu)
    g,a=design(INIT,GAIN,d)
    v,r=mean_factors(d)
    ds=columns((1j*r*v).reshape(1,K,S,d.m).sum(2))[0]
    h=fast_curve(d,np.zeros(1))[0]
    D=a['D'][0]
    W=a['W'][0]
    center=stack(a['last'])[0]+a['bias'][0]
    direction=stack(1j*d.freq*unstack(center+D@h))+D@ds
    a0=W@direction
    b=clock_std(d)*a0
    rho=np.linalg.norm(b)
    U=null_space(a0[None])if scenario=='normal'else np.eye(4)
    slope=U.T@b if scenario!='normal'else np.zeros(3)
    p=U.shape[1]
    return dict(d=d,g=g,a=a,D=D,W=W,L=a['L'][0],center=center,b=b,rho=rho,U=U,
                tangent=(U.T@a0)/np.linalg.norm(a0),slope=slope,p=p,dim=p*(p+3)//2)


def mesh(meta,radius=9.5,rate=72.):
    d=meta['d']
    if d.nu==0.:w=np.zeros(1)
    else:
        n=max(96,int(np.ceil(rate*max(1.,meta['rho'])*(radius/9.5))))
        if n%2:n+=1
        w=np.linspace(-radius,radius,n+1)
    prior=-.5*w*w
    if len(w)>1:prior[[0,-1]]-=np.log(2.)
    prior-=logsumexp(prior)
    ell=w*clock_std(d)
    rot=phasor(-ell[:,None]*d.freq)
    offset=meta['center']+fast_curve(d,ell)@meta['D'].T
    return rot,offset,prior


def physical_data(meta,n,seed,controls=True,reverse=False,verify=False):
    d=meta['d']
    z=np.repeat(INIT,n,axis=0)
    t=np.repeat(GAIN,n,axis=0)
    e,c=draws(n,d,seed)
    q=physical(z,t,e,c,d)
    out=dict(y=q['end'],peak=q['peak'])
    if reverse:
        out['paired']=physical(z[:n//2],t[:n//2],-e[:n//2],-c[:n//2],d,False)['end']
    if not controls:return out
    phi=q['phi'][:,-1]
    w=phi/clock_std(d)if d.nu>0 else np.zeros(n)
    D,W,U=meta['D'],meta['W'],meta['U']
    g=meta['g']
    aa,bb=g['A'][0],g['B'][0]
    Vh=stack(np.einsum('kij,nkj->ni',aa,q['heat'])+np.einsum('kij,nkj->ni',bb,q['heat'].conj()))
    H=columns(_phase(c,d.nu*np.sqrt(d.h),d.m)[:,:,d.m:])
    mean=fast_curve(d,phi)
    P=meta['a']['phasecov'][0]
    normal=U.T@W
    r=(H-mean)@D.T@normal.T
    V=Vh@normal.T+r
    fmt=lambda x,y:(x,y)
    moment=lambda x:x[:,:,None]*x[:,None,:]
    full=fmt(V,moment(V)-np.eye(meta['p']))
    y0,u0,S0=_micro(stack(z),t,e,c,*d.factors,d.h,d.nu,d.detune,d.m)
    offset=meta['center']+mean@D.T
    y=(y0-offset)@normal.T
    u=(u0-offset)@normal.T
    cov=normal@S0@normal.T
    micro=fmt(y-u,moment(y)-moment(u)-cov)
    microphase=fmt(micro[0]+r,micro[1]+moment(r)-normal@P@normal.T)
    out.update(full=full,micro=micro,microphase=microphase,w=w)
    if verify:
        x=(stack(q['end']*phasor(-phi[:,None]*d.freq))-offset)@normal.T
        out.update(x=x,r=r,V=V,conditional=u,affine=y,covariance=cov)
    return out


def pack(meta,y,angular,radius=RADIUS,prune=True,batch=64):
    """Store candidates sufficient for all parameters in the specified ball."""
    rot,B,prior=angular
    U,W=meta['U'],meta['W']
    p=meta['p']
    feat=[]
    weights=[]
    count=[]
    for j in range(0,len(y),batch):
        x=(stack(y[j:j+batch,None]*rot)-B)@W.T
        norm=np.sum(x*x,axis=2)
        a=prior-.5*norm
        best=a.argmax(1)
        if prune:
            # ||F(v)||^2=(||v||^4+p)/2, v=U^T x.
            r=np.sqrt(.5*(norm*norm+p))
            z=a[np.arange(len(a)),best][:,None]
            r0=r[np.arange(len(a)),best][:,None]
            keep=a-z+radius*(r+r0)+2.*np.log1p(r)>=-55.
        else:keep=np.ones_like(a,dtype=bool)
        feat.append(features(x[keep]@U))
        weights.append((a-logsumexp(a,axis=1,keepdims=True))[keep])
        count.append(keep.sum(1))
    ix=np.r_[0,np.cumsum(np.concatenate(count))]
    return np.concatenate(feat),np.concatenate(weights),ix


def part(records,i,j):
    F,p,s=records
    return F[s[i]:s[j]],p[s[i]:s[j]],s[i:j+1]-s[i]


@njit
def chunks(theta,F,lp,bounds,deriv):
    """Compute log moments and derivatives about the calibration point."""
    n=len(bounds)-1
    p=len(theta)
    loss=np.empty(n)
    grad=np.zeros(p)
    hess=np.zeros((p,p))
    f=np.empty(p)
    a=np.empty(len(lp))
    for i in range(n):
        start=bounds[i]
        stop=bounds[i+1]
        mx=-1.e300
        for k in range(start,stop):
            q=lp[k]
            for j in range(p):q+=F[k,j]*theta[j]
            a[k]=q
            mx=max(mx,q)
        den=0.
        for k in range(start,stop):
            w=exp(a[k]-mx)
            a[k]=w
            den+=w
        loss[i]=-(mx+log(den))
        if not deriv:continue
        f.fill(0.)
        for k in range(start,stop):
            w=a[k]/den
            for j in range(p):
                v=w*F[k,j]
                f[j]+=v
                for h in range(j+1):
                    hess[j,h]-=v*F[k,h]
        for j in range(p):
            grad[j]-=f[j]
            for h in range(j+1):
                hess[j,h]+=f[j]*f[h]
    for j in range(p):
        for h in range(j):hess[h,j]=hess[j,h]
    return loss,grad/n,hess/n


def targets(meta,data,method):
    """Return M1, M2 and the geometry for each centered control."""
    b=meta['slope']
    p=len(b)
    n=len(data['y'])
    if method in ('raw','pair','zero'):
        return np.zeros((n,p)),np.zeros((n,p,p)),np.zeros(p),1.
    source=method if method in ('micro','microphase')else 'full'
    D,E=data[source]
    if method=='all':return D,E,np.zeros(p),1.
    if method=='hard':
        if p==3:return D,E,np.zeros(p),1.
        return D,E,meta['tangent'],0.
    if method not in ('finite','micro','microphase'):raise KeyError(method)
    w=data['w']
    B=b[:,None]*b[None,:]
    add=w[:,None,None]*(D[:,:,None]*b+b[None,:,None]*D[:,None,:])
    return D+w[:,None]*b,E+add+(w*w-1.)[:,None,None]*B,b,1.


def compress(M):
    D,E,b,offset=M
    p=len(b)
    m=D.mean(0)
    S=E.mean(0)
    e=encode(m,S)
    A=np.zeros((len(e),p))
    A[p:]=layout(p)[2]@b
    a=np.zeros(len(e))
    a[:p]=b
    beta=A@b
    norm=offset+b@b
    direction=A@m
    H=A@S@A.T-a[:,None]*direction[None,:]-direction[:,None]*a[None,:]
    gradient=A@S@b-a*(m@b)
    value=.5*b@S@b
    # Combine linear and rational terms first. Their large tangential
    # coefficients cancel for strong clocks at every parameter value.
    first=e+(gradient-beta*(value/norm))/norm
    second=(H+np.outer(e,beta)+np.outer(beta,e))/norm
    return np.zeros_like(e),beta/norm,1.,second,first,0.


def centered(theta,control):
    e,beta,norm,H,g0,r0=control
    den=norm+theta@beta
    grad=g0+H@theta
    num=r0+.5*theta@(grad+g0)
    v=(grad-beta*(num/den))/den
    h=(H-v[:,None]*beta[None,:]-beta[:,None]*v[None,:])/den
    return theta@e+(num/den-r0/norm),e+v,h


def control_per_point(theta,M):
    m,E,b,offset=M
    p=len(b)
    v,A=decode(theta,p)
    u=b+A@b
    den=offset+b@u
    h=A-np.outer(u,u)/den+np.outer(b,b)/(offset+b@b)
    w=v-u*(b@v)/den
    return m@w-.5*np.einsum('nij,ij->n',E,h)


def objective(theta,p,records,tuning):
    h,g,G=normalization(theta,p)
    u,v,C=centered(theta,tuning)
    vals,b,H=chunks(theta,*records,True)
    return h+u+vals.mean(),g+v+b,G+C+H


def evaluate(theta,p,records,M=None):
    h=normalization(theta,p)[0]
    loss=h+chunks(theta,*records,False)[0]
    if M is not None:loss+=control_per_point(theta,M)
    return loss


def solveball(H,g,radius):
    l,U=np.linalg.eigh(H)
    b=U.T@g
    if l[0]>0. and np.linalg.norm(b/l)<=radius:return -(U@(b/l))
    # Solve the secular equation in the distance from the leftmost pole.
    # This also covers local negative Hessian eigenvalues in strong clocks.
    l=l-min(l[0],0.)
    if l[0]==0. and np.linalg.norm(b[l==0.])<1.e-15:
        q=np.divide(-b,l,out=np.zeros_like(b),where=l>0.)
        if np.linalg.norm(q)<=radius:
            q[0]=np.sqrt(max(0.,radius*radius-q@q))
            return U@q
    lo=0.
    hi=np.linalg.norm(b)/radius+1.
    for j in range(64):
        q=.5*(lo+hi)
        if np.sum((b/(l+q))**2)>radius*radius:lo=q
        else:hi=q
    return -(U@(b/(l+hi)))


def fit(meta,records,M,radius=RADIUS,tol=3.e-8,steps=40,extra=None):
    p=meta['p']
    c=compress(M)
    theta=np.zeros(meta['dim'])
    def fn(t):
        base=objective(t,p,records,c)
        if extra is None:return base
        return tuple(x+y for x,y in zip(base,extra(t)))
    value,g,H=fn(theta)
    initial=g.copy()
    eig=np.linalg.eigvalsh(H)[0]
    fallback=0
    for j in range(steps):
        y=theta-g
        kkt=np.linalg.norm(theta-y*min(1.,radius/max(1.e-15,np.linalg.norm(y))))
        if kkt<tol:break
        step=solveball(H,g-H@theta,radius)-theta
        if g@step>=-1.e-10*(step@step):
            # An indefinite quadratic model may point uphill. Fall back to
            # minimizing the original criterion with an exact ball constraint.
            fallback=1
            break
        for k in range(25):
            new=theta+step
            nxt,v,G=fn(new)
            if nxt<=value+1.e-4*(g@step)+1.e-13:
                value,g,H,theta=nxt,v,G,new
                eig=min(eig,np.linalg.eigvalsh(H)[0])
                break
            step*=.5
        else:
            fallback=1
            break
    else:fallback=1
    if fallback:
        from scipy.optimize import minimize
        cons=dict(type='ineq',fun=lambda t:radius**2-t@t,jac=lambda t:-2.*t)
        result=minimize(lambda t:fn(t)[:2],theta,method='SLSQP',jac=True,
                        constraints=cons,options=dict(maxiter=160,ftol=2.e-13))
        j+=result.nit
        theta=result.x
        theta*=min(1.,radius/max(1.e-15,np.linalg.norm(theta)))
        value,g,H=fn(theta)
        eig=min(eig,np.linalg.eigvalsh(H)[0])
        y=theta-g
        kkt=np.linalg.norm(theta-y*min(1.,radius/max(1.e-15,np.linalg.norm(y))))
        if kkt>5.e-6:raise ArithmeticError(('Stationarity failed',kkt,value,eig,result.message))
    info=dict(kkt=kkt,norm=np.linalg.norm(theta),steps=j,loss=value,min_eig=eig,
              gap=max(0.,theta@g+radius*np.linalg.norm(g)),fallback=fallback,
              grad=initial@initial,edge=int(np.linalg.norm(theta)>radius-1.e-7))
    return theta,info

def curvature_certificate(meta,records,radius=RADIUS):
    """Conservative lower bound on the full-ball raw empirical Hessian."""
    p=meta['p']
    F,lp,idx=records
    weight=np.exp(lp)
    prior=np.add.reduceat(weight,idx[:-1])
    means=np.add.reduceat(F*weight[:,None],idx[:-1],axis=0)/prior[:,None]
    delta=F-np.repeat(means,np.diff(idx),axis=0)
    logw=lp+radius*np.linalg.norm(delta,axis=1)-np.repeat(np.log(prior),np.diff(idx))
    if np.max(logw)>600:return -1.e100
    H=delta.T@(delta*np.exp(logw)[:,None])/len(means)
    smallest=1./(1.+SQ*radius)
    maxmu=radius/(1.-SQ*radius)
    spread=np.linalg.norm(np.array([[1.,SQ*maxmu],[0.,1.]]),ord=2)
    return smallest**2/spread**2-np.linalg.eigvalsh(.5*(H+H.T))[-1]


def lower_control(M,radius=RADIUS):
    """Norm bound on the rational part of the correction at all parameters."""
    _,beta,_,H,g,_=compress(M)
    b=np.linalg.norm(beta)
    d=1.-radius*b
    if d<=0.:raise ArithmeticError('Invalid control denominator')
    h=np.linalg.norm(H,ord=2)
    q=np.linalg.norm(g)
    return h/d+2.*b*(q+radius*h)/(d*d)+2.*b*b*(radius*q+.5*radius*radius*h)/(d*d*d)
