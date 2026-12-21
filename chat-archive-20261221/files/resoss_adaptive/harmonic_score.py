"""Second resonant harmonic in the likelihood, with exact conditional integration over clean states."""
from common import *
from systems import params,noise,low_independent,low_path,high
from levels import skeleton_fn
def unit(x):return x/np.maximum(abs(x),1.e-12)
def harmonic(X,m=2):
    return unit(X[:,:,1])*unit(X[:,:,0]).conj()**m
def world(n,seed,eps=.06,stress=False,on=False):
    p=params(n,seed,stress)
    p['nonlinear'][:]=on
    p['kappa']=np.random.default_rng(seed+8).uniform(.28,.96,n)*np.random.default_rng(seed+9).choice([-1.,1.],n)*on
    w,rot=low_independent(p,seed+1,eps)
    z=low_path(p,w,rot,eps,'avg')
    x=z+noise(p,seed+2,12)
    R=rot.copy()
    R[:,:,1]*=np.exp(1j*eps*p['delta'])[None]
    return p,x,z,R
def kalman(p,x,z0,R,eps):
    """Smoother at zero coupling. Condition on actual rotations, initial state and nuisance in training."""
    A=np.exp(-p['gamma']*eps)
    Q=-np.expm1(-2*p['gamma']*eps)*p['force']*.5
    sig=p['sigma']**2
    f=np.empty_like(x);f[:,0]=z0
    V=np.zeros(x.shape);Vp=np.zeros(x.shape)
    for j in range(1,x.shape[1]):
        pred=R[j-1]*A*f[:,j-1]
        U=A*A*V[:,j-1]+Q;Vp[:,j]=U
        gain=U/(U+sig)
        f[:,j]=pred+gain*(x[:,j]-pred)
        V[:,j]=sig*gain
    s=f.copy()
    for j in range(x.shape[1]-2,0,-1):
        s[:,j]+=A*V[:,j]/Vp[:,j+1]*(s[:,j+1]*R[j].conj()-A*f[:,j])
    return s,Q
def complete(p,z,R,eps,m=2):
    A=np.exp(-p['gamma']*eps)
    Q=-np.expm1(-2*p['gamma']*eps)*p['force']*.5
    e=(z[:,1:]*R.transpose(1,0,2).conj()-A[:,None]*z[:,:-1])/Q[:,None]
    a,b=z[:,:-1].transpose(2,0,1)
    u,v=e.transpose(2,0,1)
    coeff=2**(-.5*(m+1))*np.sqrt(A[:,0]**m*A[:,1])
    attenuation=np.exp(-.5*m*m*eps*p['clock']**2*(~p['shared']))
    w=(m*u.conj()*a.conj()**(m-1)*b-v*a.conj()**m).sum(1)
    return 1j*attenuation*coeff*np.exp(.5j*eps*p['delta'])*w
def fisher(p,x,z0,R,eps,m=2):
    s,_=kalman(p,x,z0,R,eps)
    return complete(p,s,R,eps,m)**2
def null_data(n,seed,eps=.06,m=2):
    p,x,z,R=world(n,seed,eps)
    raw=complete(p,z,R,eps,m)**2
    smooth=fisher(p,x,z[:,0],R,eps,m)
    return x,raw,smooth
def make(n,seed,eps=.06,m=2):
    assert n%2048==0
    y=[null_data(2048,seed+j*100,eps,m) for j in range(n//2048)]
    return [np.concatenate(a) for a in zip(*y)]
def measured(n,seed,eps,stress,on,lam=1.):
    assert n%512==0
    vals=[]
    for j in range(n//512):
        s=seed+100*j
        p=params(512,s,stress)
        p['nonlinear'][:]=on
        p['kappa']=np.random.default_rng(s+8).uniform(.28,.96,512)*np.random.default_rng(s+9).choice([-1.,1.],512)*on*lam
        vals.append(high(p,s+1,eps,11,False)[0]+noise(p,s+2,12))
    return np.concatenate(vals)
def kalman_check(p,x,z,R,eps):
    # Full Gaussian conditioning in a frame that removes all rotations.
    f,_=kalman(p,x,z[:,0],R,eps)
    strip=np.concatenate([np.ones_like(x[:,:1]),np.cumprod(R.transpose(1,0,2),axis=1)],axis=1)
    x=x*strip.conj()
    t=np.arange(12)[None]
    maxerr=0.
    for j in range(2):
        d=p['gamma'][:,j,None]*eps
        a=np.exp(-d*t)
        C=p['force'][:,j,None,None]*.5*(np.exp(-d[:,:,None]*abs(t[:,:,None]-t[:,None,:]))-a[:,:,None]*a[:,None,:])
        B=C+p['sigma'][:,j,None,None]**2*np.eye(12)
        mean=a*z[:,[0],j]
        ch=np.linalg.solve(B,(x[:,:,j]-mean)[...,None])
        exact=mean+np.matmul(C,ch)[...,0]
        maxerr=max(maxerr,float(abs(f[:,:,j]-exact*strip[:,:,j]).max()))
    return maxerr
def coefficient_check(eps=.06):
    p,x,z,R=world(16,101000000,eps)
    e=kalman_check(p,x,z,R,eps)
    w=complete(p,z,R,eps)
    q=-np.expm1(-2*p['gamma']*eps)*p['force']*.5
    # Test original averaged m=2 midpoint transition density over a rotated observed path.
    def fn(t):
        vals=[]
        for beta in np.arange(12)*np.pi/6:
            Z=z*np.array([1,np.exp(1j*beta)])
            p['kappa'][:]=0.
            off=skeleton_fn(p,eps,'avg')
            a=[off(v) for v in Z[:,:-1].transpose(1,0,2)]
            p['kappa'][:]=t/eps
            on=skeleton_fn(p,eps,'avg')
            b=[on(v) for v in Z[:,:-1].transpose(1,0,2)]
            a=np.array(a);b=np.array(b)
            rot=R.copy()
            rot[:,:,1]*=np.exp(-1j*eps*p['delta'])
            resid=Z[:,1:].transpose(1,0,2)*rot.conj()-a
            lp=(((b-a).conj()*resid).real-.5*abs(b-a)**2)/q
            vals.append(2.*np.exp(-2j*beta)*np.expm1(lp.sum((0,2))))
        return np.mean(vals,0)
    def center(t):return (fn(t)+fn(-t))/(2*t*t)
    rich=(4*center(1.e-5)-center(2.e-5))/3
    err=abs(4*rich-w*w).max()/(1.+abs(w*w).max())
    assert err<2.e-6 and e<1.e-11,(err,e)
    return dict(rotational_density=err,smoother=e)
def checks():
    result=coefficient_check()
    rows=[]
    for m in (2,3):
        for eps in (.015,.06):
            x,u,v=make(65536,101200000,eps,m)
            # Check conditional centering and orthogonality to real and imaginary parts of smoother.
            e=(u-v)*v.conj()
            zr,zi=[abs(z.mean())/z.std()*np.sqrt(len(z)) for z in (e.real,e.imag)]
            ratio=inner(v,v.conj()).real/inner(u,u.conj()).real
            assert max(zr,zi)<5.
            rows.append(dict(m=m,eps=eps,variance_ratio=ratio,real_z=zr,imag_z=zi))
    save('harmonic_teacher',rows);record('harmonic_check',result)
    print(result,rows)
if __name__=='__main__':checks()
