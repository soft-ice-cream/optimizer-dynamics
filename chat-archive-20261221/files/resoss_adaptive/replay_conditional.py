"""Clock resampling for observed free oscillator histories, no hidden sensor metadata."""
from common import *
from replay import measured,replay
from transport import geometry
def moving(rng,shape):
    # Gaussian with covariance diag 2/3, first off-diagonals 1/6.
    x=rng.standard_normal((*shape[:-1],shape[-1]+1))
    return (x[...,1:]+x[...,:-1])/np.sqrt(6.)+rng.standard_normal(shape)/np.sqrt(3.)
def solve(d,e,b):
    u=d.copy(); w=b.copy()
    if d.shape!=b.shape[:-1] or d.shape[:-1]!=e.shape[:-1] or d.shape[-1]!=e.shape[-1]+1:
        raise ValueError('shape mismatch')
    for j in range(1,d.shape[-1]):
        ratio=e[...,j-1]/u[...,j-1]
        u[...,j]-=ratio*e[...,j-1]
        w[...,j,:]-=ratio[...,None]*w[...,j-1,:]
    w[...,-1,:]/=u[...,-1,None]
    for j in range(d.shape[-1]-2,-1,-1):
        w[...,j,:]=(w[...,j,:]-e[...,j,None]*w[...,j+1,:])/u[...,j,None]
    return w
def clock(y,eps,seed,sample=True,prior=False,details=False,scale=1.):
    P=y.shape[-1]
    n,N,K=y.shape[:3]
    out=geometry(y.reshape(-1,K,P),eps)
    z=out['z']
    delta=np.angle(z[:,1:]*z[:,:-1].conj())
    r=np.sqrt(np.maximum(abs(z)**2-2.*out['sigma'][:,None],.05))
    base=np.sqrt(.1375*.465*eps)/(.5*(r[:,:-1]+r[:,1:]))
    noise=np.sqrt(out['sigma'])[:,None]/r
    speed=np.sqrt(eps*out['speed'])[:,None]
    drift=eps*1.3/np.sqrt(3.)
    # t = c + thermal + difference(sensor). c has tridiagonal + static drift law.
    diag=(speed**2+base**2)*(2./3.)+noise[:,:-1]**2+noise[:,1:]**2
    sub=(speed**2+base[:,:-1]*base[:,1:])/6.-noise[:,1:-1]**2
    rng=np.random.default_rng(seed)
    if sample:
        c=speed*moving(rng,delta.shape)+drift*rng.standard_normal(speed.shape)
        obs=c+base*moving(rng,delta.shape)+np.diff(noise*rng.standard_normal(noise.shape),axis=-1)
    else:c=obs=np.zeros_like(delta)
    rhs=np.stack([delta-np.asarray(obs)*scale,np.ones_like(delta)],axis=-1)
    h=solve(diag,sub,rhs)
    mu=drift**2*h[:,:,0].sum(1,keepdims=True)/(1.+drift**2*h[:,:,1].sum(1,keepdims=True))
    off=h[:,:,0]-mu*h[:,:,1]
    signal=off*(2./3.)
    signal[:,1:]+=off[:,:-1]/6.
    signal[:,:-1]+=off[:,1:]/6.
    v=c if prior else scale*c+speed**2*signal+mu
    if details:return v,(speed,base,noise,drift,delta,diag,sub)
    return v.reshape(n,N,K-1)
def predict(y,A,mode,seed,eps=.06,lam=1.):
    if mode in ('constant','phase','chirp','cubic','frequency','filter','shuffled'):
        return replay(y,A,eps,lam,mode)
    if mode not in ('condition','mean','wave','partial','prior','empirical'):
        raise ValueError(mode)
    a=clock(y,eps,seed,sample=mode!='mean',prior=mode=='prior',scale=.5 if mode=='partial' else 1.)
    gamma=.1375
    if mode=='empirical':
        gamma=np.random.default_rng(seed+1).uniform(.055,.22,y.shape[:2])
    # The "known" argument denotes the externally supplied increments here.
    # They were reconstructed entirely from y and independent randomness above.
    return replay(y,A,eps,lam,'known',clock=a,gamma=gamma,wave=mode=='wave')
def check():
    from replay import simulate
    rng=np.random.default_rng(1705000111)
    y=simulate(1,5,12,1705000150)['free']
    x,(speed,base,noise,drift,delta,d,e)=clock(y,.06,0,False,details=True)
    err=0.
    for i in range(5):
        W=np.eye(11)*2./3.+(np.eye(11,k=1)+np.eye(11,k=-1))/6.
        G=speed[i]**2*W+drift**2
        T=base[i,:,None]*W*base[i,None,:]
        D=np.diff(np.eye(12),axis=0)
        V=G+T+(D*noise[i]**2)@D.T
        m=G@np.linalg.solve(V,delta[i])
        err=max(err,abs(m-x[i]).max())
        assert err<1.e-11
        if i==0:
            cov=G-G@np.linalg.solve(V,G)
            mu=m
    ys=np.repeat(y[:,0:1],30000,0)
    samples=np.concatenate([clock(ys[j:j+512],.06,1705001000+j)for j in range(0,len(ys),512)])[:,0]
    L=np.linalg.cholesky(cov)
    z=np.linalg.solve(L,(samples-mu).T)
    defect=max(abs(np.cov(z)-np.eye(11)).max(),abs(z.mean(1)).max())
    assert defect<.045
    vals=dict(n=len(ys),meanerr=err,standard_defect=defect)
    record('replay_conditional_check',vals)
    print(vals)
if __name__=='__main__':check()
