"""Mechanism check: a predictable, path-dependent Gaussian model in slow angle and log amplitudes.
All functions here depend only on past observations, the global nominal distribution and a fixed gap."""
from proxy import *
from scipy.linalg import block_diag
from dataclasses import dataclass,replace
from gaussian import observe,drift,settings,project
@dataclass(frozen=True)
class Spec:
    kind:str='gauge'        # constant / diag / linear / gauge / signed / stationary
    transfer:float=1.       # sign of the action channel only
    ratio:int=2             # angular relation only; the prediction target is unchanged
    shift:float=0.          # initial angle calibration control
    amplitude:str='fixed'   # fixed, normalized, absolute
    fade:bool=True
    drift:float=1.          # scales the resonant angular and radial coefficients
    clock:str='binary'
BASE=Spec()
LABELS={
    'constant':Spec('constant'),'diag':Spec('diag'),'linear':Spec('linear'),
    'gauge':BASE,'phase':replace(BASE,transfer=0.),'backwards':replace(BASE,transfer=-1.),
    'no_fade':replace(BASE,fade=False),'wrong':replace(BASE,ratio=1),
    'stationary':Spec('stationary',transfer=0.,fade=False),'gauge_amp':replace(BASE,amplitude='normalized'),
    'signed':Spec('signed'),'signed_phase':Spec('signed',transfer=0.),
    'signed_reverse':Spec('signed',transfer=-1.),'signed_shift':Spec('signed',shift=np.pi/2),
    'signed_amp':Spec('signed',amplitude='normalized'),'signed_absolute':Spec('signed',amplitude='absolute')}
def prior_factor():
    U,D=drift()
    return np.sqrt(U[0,0]),U[0,1]/np.sqrt(U[0,0]),np.sqrt(U[1,1]-U[0,1]**2/U[0,0])
def matrix(past,spec=BASE,eps=.06):
    """Predictable design row t is used for the NEXT increment. No centering at the last frame."""
    n,T=past.shape[:2]
    F=np.zeros((n,T,4,3))
    if spec.kind in ('constant','linear','diag'):
        if spec.kind=='linear':F[:,:,1,2]=1.3/np.sqrt(3.)
        else:
            U,D=drift()
            if spec.kind=='diag':U=np.diag(np.diag(U))
            F[:,:,:2,:2]=np.linalg.cholesky(U)
        return F*eps
    a,b=unit(past).transpose(2,0,1)
    q=b*a.conj()**spec.ratio
    cx,cy,det=prior_factor()
    if spec.kind!='signed':q=q*q[:,[0]].conj()
    if spec.kind=='stationary':q[:]=1.
    q=q*np.exp(1j*spec.shift)
    cs=q.real;sn=q.imag
    if spec.kind=='signed':
        co=np.stack([np.sqrt(2.)*cs,np.zeros_like(sn)],-1)
        si=np.stack([np.sqrt(2.)*sn,np.zeros_like(cs)],-1)
    else:
        co=np.stack([cs,-sn],-1);si=np.stack([sn,cs],-1)
    if spec.amplitude!='fixed':
        I=abs(past)**2
        if spec.amplitude=='normalized':
            scale=(I[:,0,0]+2*I[:,0,1])/3
            I*=1.15/np.maximum(scale[:,None,None],1.e-12)
        I=np.clip(I,.18,3.2)
        cx=cx*np.sqrt(I[:,:,1:2]/1.15)
        cy=cy*I[:,:,0:1]/np.sqrt(1.15*I[:,:,1:2])
    F[:,:,0,:2]=cx*co
    F[:,:,1,:2]=cy*co
    F[:,:,2,:2]=-.5*spec.transfer*cx*si
    F[:,:,3,:2]=spec.transfer*cy*si
    F[:,:,:,:2]*=spec.drift
    F[:,:,1,2]=det
    return F*eps
@lru_cache(None)
def noise_bank(mode='coarse',eps=.06,clock='binary'):
    result=[]
    D=drift()[1]
    T=2*np.eye(11)-np.eye(11,k=1)-np.eye(11,k=-1)
    for rho,weight,Q,R,U in settings(mode,eps):
        if clock=='diagonal':
            Q=np.diag(np.diag(Q))
        S=block_diag(Q,D*eps*np.eye(2))
        A=block_diag(R,np.diag(np.diag(R)/[4.,1.]))
        C=np.kron(np.eye(11),S)+np.kron(T,A)
        B=np.zeros((2,44));B[:,-4:-2]=-R
        W=np.linalg.inv(C)
        J=B@W
        logp=np.log(weight)-.5*np.linalg.slogdet(C)[1]
        rate=.5*(Q[0,0]+Q[1,1]-2*Q[0,1])
        vr=np.stack([h*Q+2*R-J@B.T for h in GRID])
        result.append((logp,W,J,vr,rate,rho))
    return tuple(result)
def increments(past,eps=.06):
    n=len(past)
    d=np.diff(np.log(np.maximum(abs(past),1.e-10)),axis=1)+.1375*eps
    return tuple(np.concatenate([z.reshape(n,11,2),d],-1).reshape(n,44) for z in observe(past))
def conditioning(y,X,prior):
    logp,W,J,var,rate,rho=prior
    n=len(X)
    A=X[:,:11].reshape(n,-1,3)
    tX=A.transpose(0,2,1)
    L=tX@W
    G=L@A+np.eye(3)
    b=(L@y[:,:,None])
    V=np.linalg.inv(G)
    m=V@b
    log=logp-.5*(np.einsum('ij,ij->i',y@W,y)-(m*b).sum((1,2))+np.linalg.slogdet(G)[1])
    return log,m,V
def forecast_gaussian(y,X,prior,spec):
    logp,W,J,var,rate,rho=prior
    log,m,V=conditioning(y,X,prior)
    n=len(X)
    ma=y@J.T
    B=J@X[:,:11].reshape(n,-1,3)
    h=np.array(GRID,dtype=float)
    P=X[:,11,:2,:]
    fut=P[:,None,:,:]*h[None,:,None,None]
    if spec.fade and spec.kind not in ('constant','linear','diag'):
        # Mean attenuation of the harmonic under the angle diffusion alone.
        # This belongs to the model definition, not an exact nonlinear filter of the true system.
        factor=-np.expm1(-rate*h)/(rate*h)
        fut[:,:,:,:2]*=factor[None,:,None,None]
    Hlag=fut-B[:,None,:,:]
    mean=ma[:,None,:]+(Hlag@m[:,None,:])[:,:,:,0]
    cov=var[None,:,:,:]+Hlag@V[:,None,:,:]@Hlag.transpose(0,1,3,2)
    proj=np.array([[1.,0.],[0.,1.],[-1.,1.]])
    phi=mean@proj.T
    vv=(proj@cov*proj).sum(3)
    return log,np.exp(1j*phi-.5*vv)
def average(logp,m):
    logp=np.stack(logp,1)
    w=np.exp(logp-logp.max(1,keepdims=True))
    w/=w.sum(1,keepdims=True)
    mom=(np.stack(m,1)*w[:,:,None,None]).sum(1)
    return project(mom),mom,w
def posterior(past,spec=BASE,mode='coarse',eps=.06):
    A=matrix(past,spec,eps)
    r=increments(past,eps)
    w=[];m=[]
    for cell in noise_bank(mode,eps,spec.clock):
        log,F=forecast_gaussian(r[int(cell[-1]>.5)],A,cell,spec)
        w.append(log);m.append(F)
    return average(w,m)
def full_solve(y,X,cell,spec):
    """Small, independently formed 44-dimensional covariance for verifying the low-rank code."""
    logp,W,J,var,rate,rho=cell
    C0=np.linalg.inv(W);B=J@C0
    A=X[:11].reshape(-1,3)
    C=C0+A@A.T
    log=logp-.5*(y@np.linalg.solve(C,y)+np.linalg.slogdet(C)[1]-np.linalg.slogdet(C0)[1])
    P=np.array([[1.,0.],[0.,1.],[-1.,1.]])
    mom=[]
    for i,h in enumerate(GRID):
        Hlag=h*X[11,:2]
        if spec.fade and spec.kind not in ('constant','linear','diag'):Hlag[:,:2]*=-np.expm1(-rate*h)/(rate*h)
        BH=B+Hlag@A.T
        U=var[i]+J@B.T+Hlag@Hlag.T
        mean=BH@np.linalg.solve(C,y)
        v=U-BH@np.linalg.solve(C,BH.T)
        mom.append(np.exp(1j*P@mean-.5*np.diag(P@v@P.T)))
    return log,np.stack(mom)
def check():
    p=arrays(64,41000000,'std')[0]
    q=real_predict(p,'coarse',.06,True)
    e0=max(abs(posterior(p,LABELS[mode])[0]-q[0]).max() for mode in ['constant','stationary'])
    errors=[];ce=[];inv=[]
    rng=np.random.default_rng(41000050)
    for key,spec in LABELS.items():
        z=p[0:3].copy()
        z[:,6:]*=np.exp(2j)
        X=matrix(p[:3],spec)
        ce.append(abs(matrix(z,spec)[:,:6]-X[:,:6]).max())
        for i in (0,14,23):
            cell=noise_bank()[i]
            y=increments(p[:3])[int(cell[-1]>.5)]
            log,F=forecast_gaussian(y,X,cell,spec)
            ref,f=full_solve(y[0],X[0],cell,spec)
            errors.extend([abs(log[0]-ref),abs(F[0]-f).max()])
        if spec.kind!='signed':
            r=p[:3]*np.exp(1j*rng.normal(size=(3,1,2)))*rng.uniform(.1,3.,(3,1,1))
            inv.append(abs(posterior(p[:3],spec)[0]-posterior(r,spec)[0]).max())
    assert max([e0]+errors+ce+inv)<2e-10,(e0,max(errors),max(ce),max(inv))
    check=dict(constant=e0,low_rank=max(errors),causal=max(ce),invariance=max(inv))
    record('resonance_check',check)
    print(check)
if __name__=='__main__':check()
