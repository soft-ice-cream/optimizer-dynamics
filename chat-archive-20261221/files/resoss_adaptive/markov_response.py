"""Moment models with a fitted oscillator response. Never evaluate the true drift.

The training interface consists of (theta,x,y), optionally standardized i.i.d.
innovations. All parameters of the one-step mean and noise level are learned.
For the two-dimensional oscillator family the fitted mean evolves in a
two-dimensional matrix algebra, so phase projection costs two time contractions.
"""
from common import *
from period_core import njit
from markov_periodic import S,simulate,natural
from math import log,exp,cos,sin,sqrt,atan2,sinh,cosh,atanh,pi,expm1
from dataclasses import dataclass
def training(seed,n):
    rng=np.random.default_rng(seed)
    t=rng.standard_normal((n,2));x=rng.standard_normal((n,2))
    z=rng.standard_normal((n,1,S,2))
    y=simulate(t,x,z)[:,-1,:]
    return t,x,y,z[:,0]
def basis(t,order,mode):
    u,v=(t*t).T
    w=u*v
    if mode=='plain':
        return np.stack([u**j*v**(d-j)for d in range(order+1)for j in range(d+1)],-1)
    if mode=='raw':
        u,v=t.T
        return np.stack([u**j*v**(d-j)for d in range(order+1)for j in range(d+1)],-1)
    if mode not in ('orbit','separate'):raise ValueError('Unknown basis.')
    return (w[:,None]/100.)**np.arange(order+1)

def design(t,x,order=2,mode='orbit'):
    p=basis(t,order,mode)
    if mode in ('plain','raw'):
        h=(p[:,:,None]*x[:,None,:]).reshape(len(t),-1)
        b=np.zeros((len(t),2,2*h.shape[-1]))
        b[:,0,:h.shape[-1]]=h;b[:,1,h.shape[-1]:]=h
        return b
    u,v=(t*t).T;w=u*v
    # I + u*v*a(w) I and a skew pair of cross terms.
    d=w[:,None]*x
    r=np.column_stack([-u*x[:,1],v*x[:,0]])
    if mode=='orbit':
        return np.concatenate([d[:,:,None]*p[:,None],r[:,:,None]*p[:,None]],axis=2)
    h=np.stack([d,r],axis=2)[:,:,:,None]*p[:,None,None,:]
    h=h.reshape(len(t),2,-1)
    q=np.zeros((len(t),2,h.shape[2]*2))
    q[:,0,:h.shape[2]]=h[:,0];q[:,1,h.shape[2]:]=h[:,1]
    return q

def transition(t,b):
    out=np.zeros((len(t),2,2));order=b['order'];mode=b['mode']
    p=basis(t,order,mode)
    if mode in ('plain','raw'):
        g=b['coef'].reshape(2,-1,2)
        out=np.eye(2)[None]+np.einsum('nd,idj->nij',p,g)
    else:
        u,v=(t*t).T;w=u*v
        a=p@b['coef'].reshape(-1,order+1).T
        out[:,0,0]=1.+a[:,0]*w
        out[:,0,1]=-a[:,1]*u
        out[:,1,0]=a[:,-1]*v
        out[:,1,1]=1.+a[:,-2]*w
    return out

@njit
def chart(a,b,c,d):
    # Return generator of the principal interpolation when stable.
    alpha=(a+d)*.5;eps=(a-d)*.5
    w=-b*c-eps*eps
    det=alpha*alpha+w
    if det<1.e-6 or det>1.e3 or (alpha<=0. and w<1.e-8):
        # Only used for off-support extrapolation of an unconstrained fit.
        return 0.,0.,0.
    if w>1.e-15:
        beta=sqrt(w);q=atan2(beta,alpha)/beta
    elif w< -1.e-15:
        beta=sqrt(-w);q=atanh(beta/alpha)/beta
    else:q=1./alpha
    return .5*log(det),w,q
@njit
def project(a,b,c,d,order):
    # Return sum_j U_j U_j^T/S, with U_j a fractional step of the fitted
    # transition. Use exact geometric sums when order=-1.
    r,w,q=chart(a,b,c,d)
    e=(a-d)*.5
    if order==-1 and w>1.e-5 and q>0.:
        beta=sqrt(w);x=q*beta
        a0=expm1(2.*r);a1=expm1(2.*r/S)
        A=a0/(a1*S) if r!=0. else 1.
        top=complex(a0-2.*(1.+a0)*sin(x)**2,(1.+a0)*sin(2.*x))
        bot=complex(a1-2.*(1.+a1)*sin(x/S)**2,(1.+a1)*sin(2.*x/S))
        f=top/(bot*S)
        X=.5*(A+f.real);Y=.5*f.imag/beta;Z=.5*(A-f.real)/w
        return X+2.*e*Y+(e*e+b*b)*Z,(b+c)*Y+e*(c-b)*Z,X-2.*e*Y+(e*e+c*c)*Z
    A=B=C=0.
    for j in range(S):
        u,v=uvstep(a,d,r,w,q,j/S,order)
        s=u+e*v;t=u-e*v
        A+=s*s+b*b*v*v;B+=v*(s*c+b*t);C+=t*t+c*c*v*v
    return A/S,B/S,C/S

@njit
def uvstep(a,d,r,w,q,t,order):
    # U_j = u I + v N where N=M-tr(M)/2 I. The polynomial branch is
    # an ordinary interpolation in (M-I), without estimating a phase.
    if order>=0:
        x=.5*(a+d)-1.
        power=1.;z=0.
        u=1.;v=0.
        for k in range(1,order+1):
            f=(t-k+1.)/k
            power,z=f*(power*x-z*w),f*(z*x+power)
            u+=power;v+=z
        return u,v
    if q==0.:return 1.,0.
    amp=exp(r*t)
    if w>1.e-15:
        beta=sqrt(w)
        return amp*cos(beta*q*t),amp*sin(beta*q*t)/beta
    if w< -1.e-15:
        beta=sqrt(-w)
        return amp*cosh(beta*q*t),amp*sinh(beta*q*t)/beta
    return amp,amp*q*t

@njit
def driver(F,z,order):
    n=len(F);out=np.empty((n,2))
    for i in range(n):
        a=F[i,0,0];b=F[i,0,1];c=F[i,1,0];d=F[i,1,1]
        r,w,q=chart(a,b,c,d)
        h=(a-d)*.5
        x=y=0.
        for j in range(S):
            u,v=uvstep(a,d,r,w,q,(S-1-j)/S,order)
            r0=z[i,j,0];r1=z[i,j,1]
            x+=u*r0+v*(h*r0+b*r1)
            y+=u*r1+v*(c*r0-h*r1)
        out[i,0]=x/sqrt(S);out[i,1]=y/sqrt(S)
    return out

@njit
def covariance(F,order=-1):
    n=len(F)
    out=np.empty_like(F)
    for i in range(n):
        a,b,c=project(F[i,0,0],F[i,0,1],F[i,1,0],F[i,1,1],order)
        out[i,0,0]=a;out[i,1,0]=b;out[i,0,1]=b;out[i,1,1]=c
    return out
def solve(X,y,ridge=0.):
    X=X.reshape(-1,X.shape[-1])
    y=y.ravel()
    # Only tiny, unregularized learning problems here. Normalize for rank tests.
    scale=np.maximum(np.linalg.norm(X,axis=0),1.e-20)
    X=X/scale
    if ridge>0.:
        z=np.linalg.solve(X.T@X+ridge*np.eye(X.shape[1]),X.T@y)
    else:z=np.linalg.lstsq(X,y,rcond=1.e-13)[0]
    return z/scale
def fit(t,x,y,z=None,mode='orbit',order=2,passes=4,motion=-1,noise='shape',ridge=0.):
    n=len(t)
    X=design(t,x,order,mode)
    h=y-x
    b=dict(coef=solve(X,h,ridge),mode=mode,order=order)
    F=transition(t,b)
    err=[]
    if z is not None:
        for j in range(passes):
            r=driver(F,z,motion)
            v=solve(np.concatenate([X,r[:,:,None]],axis=2),h,ridge)
            b['coef']=v[:-1];scale=v[-1]
            F=transition(t,b)
            err.append(np.sqrt(np.mean((y-(F@x[:,:,None])[:,:,0]-scale*r)**2)))
    e=y-(F@x[:,:,None])[:,:,0]
    b.update(err=np.array(err),motion=motion,noise=noise)
    if noise=='common':
        b.update(base=e.T@e/n,scale=0.)
    elif noise in ('shape','motion'):
        if z is None:
            Q=covariance(F)
            # Maximum-likelihood scale in a known covariance family.
            scale=np.sqrt((e*np.linalg.solve(Q,e[:,:,None])[:,:,0]).mean())
        b.update(base=np.zeros((2,2)),scale=scale)
    else:raise ValueError('Noise model')
    b['sigma']=np.sqrt((e*e).mean())
    return b
@njit
def coefficients(F,Q):
    out=np.empty((len(F),11))
    for i in range(len(F)):
        p=(F[i,0,0],F[i,0,1],F[i,1,0],F[i,1,1],Q[i,0,0],Q[i,0,1],Q[i,1,1])
        a=natural(p)
        for k in range(11):out[i,k]=a[k]
    return out
def evalfit(t,b):
    F=transition(t,b)
    if b['noise']=='common':Q=np.broadcast_to(b['base'],F.shape)
    else:Q=b['scale']**2*covariance(F,-1 if b['noise']=='shape'else b['motion'])
    return F,Q
def score(t,b):
    return coefficients(*evalfit(t,b))
def check():
    from markov_periodic import matrices,unpack,STEP,SIG
    from scipy.linalg import fractional_matrix_power
    t,x,y,z=training(3500086500,256)
    actual=np.array([unpack(matrices(*u))for u in t**2])
    F=actual[:,0]
    Q=actual[:,1]
    true=(F@x[:,:,None])[:,:,0]+np.sqrt(S*STEP)*SIG*driver(F,z,-1)
    e=abs(y-true).max()
    c=abs(Q-S*STEP*SIG**2*covariance(F)).max()
    print('simulator',e,c,flush=True)
    assert max(e,c)<1.e-11
    rows=[]
    for mode in ('orbit','separate','plain','raw'):
        order=3 if mode=='orbit' else 2
        b=fit(t,x,y,z,mode=mode,order=order)
        F=transition(t,b)
        a=y-(F@x[:,:,None])[:,:,0]
        diff=abs(y-x-(design(t,x,order,mode)@b['coef'])-a).max()
        R=covariance(F);u=driver(F,z,-1)
        delta=0.
        power=.0
        for k in range(4):
            mats=np.stack([fractional_matrix_power(F[k],(S-1-j)/S)for j in range(S)])
            delta=max(delta,abs((mats@mats.transpose(0,2,1)).mean(0)-R[k]).max())
            power=max(power,abs((mats@z[k,:,:,None]).sum(0)[:,0]/np.sqrt(S)-u[k]).max())
        print(mode,diff,delta,power,b['err'])
        assert max(diff,delta,power)<1.e-8
        rows.append(dict(mode=mode,sim=e,q=c,mean=diff,cov=delta,driver=power))
    save('markov_response_check',rows)
if __name__=='__main__':check()
