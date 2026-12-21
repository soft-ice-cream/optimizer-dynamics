"""Condition a failed transducer on contemporary observations of its three peers.

Sensor index zero is always the failed transducer. The only current input
has shape [batch,3,2]. No current readings of sensor zero are accepted.
"""
from rotorx_core import *
from scipy.special import hyp2f1,gammaln,softmax,i0e,i1e
from scipy.interpolate import CubicSpline
from numpy.polynomial.hermite import hermgauss
from functools import lru_cache
from math import comb,factorial
S=4
P=S-1
SHAPE=H-S+1
HARMONIC=1./.08
RATES=(.0001,.001,.01)
RELAX=((.1,.25),(.1,1.),(.1,4.),(.4,.25),(.4,1.),(.4,4.),(1.6,.25),(1.6,1.),(1.6,4.))
@lru_cache(None)
def angular_kernel(a):
    u=np.linspace(0.,1.,8193)
    values=np.sqrt(np.pi)/2.*np.exp(gammaln(a+.5)-gammaln(a))*hyp2f1(.5,1.5-a,2.,u)
    return CubicSpline(u,values)
def angular(mu,scale,a=H):
    power=abs(mu)**2
    den=scale+power
    if np.min(scale)<=0. or not np.isfinite(den).all():raise ArithmeticError('positive conditional variance required')
    v=angular_kernel(a)(power/den)
    return mu*v/np.sqrt(den)
@lru_cache(None)
def temporal(h,dt,trend=HARMONIC,tau=1.,strength=0.):
    if h not in HORIZONS or dt<=0. or tau<=0. or min(trend,strength)<0.:raise ValueError('temporal model')
    t=np.r_[I,H-1+h]
    G=np.eye(H+1)+trend+strength*np.exp(-dt*abs(t[:,None]-t)/tau)
    K=np.linalg.inv(G[:H,:H]);v=G[H,:H]@K
    residual=G[H,H]-v@G[:H,H]
    if residual<=0.:raise ArithmeticError
    return K,v,residual
def check(history,current,m,h):
    if not(0<len(history)and history.shape==(len(history),S,H,2)and current.shape==(len(history),P,2)
            and m in (2,3,4)and h in HORIZONS):raise ValueError('one failed sensor, three peers')
    if not all(np.iscomplexobj(z)and np.isfinite(z).all()for z in (history,current)):raise ValueError
    amplitude=np.sqrt(np.mean(abs(history)**2,axis=2))
    if amplitude.min()<=0.:raise ValueError('empty band')
    return history.astype(complex)/amplitude[:,:,None,:],current.astype(complex)/amplitude[:,1:,:],amplitude
def velocity(history,m,N=4096,ridge=.08):
    """Common speed from past measurements alone. No current value is used."""
    if N<128 or int(N)!=N:raise ValueError('grid')
    n=len(history);idx=m*np.arange(N)%N
    x,y=history.transpose(3,0,1,2)
    def term(z):
        p=z/np.sqrt(np.sum(abs(z)**2,axis=2,keepdims=True))
        return -H*np.log(H+ridge-abs(np.fft.fft(p,n=N,axis=2))**2).sum(1)
    w=[];quality=[]
    for j in parts(n,24):
        ell=term(x[j])+term(y[j])[:,idx]
        best=np.argmax(ell,axis=1)
        local=np.take_along_axis(ell,(best[:,None]+np.arange(-1,2))%N,axis=1)
        denom=2.*local[:,1]-local[:,0]-local[:,2]
        fine=.5*(local[:,2]-local[:,0])/np.maximum(denom,1.e-12)
        rate=2.*np.pi*(best+fine)/N
        p=softmax(ell,axis=1)
        moment=p@char(2.*np.pi*np.arange(N)/N)
        coherence=abs(moment)
        quality.append(np.column_stack([coherence,1./np.maximum(1.e-8,denom)*(2.*np.pi/N)**2]))
        w.append(angle(rate))
    return np.concatenate(w),np.concatenate(quality)
def transform(history,current,m,h,frequency=None,N=4096):
    x,u,a=check(history,current,m,h)
    if frequency is None:frequency=velocity(x,m,N)
    rate,quality=frequency
    ticks=np.r_[I,H-1+h]
    carrier=char(rate[:,None,None]*ticks[:,None]*np.array([1.,m]))
    v=(x*carrier[:,None,:H].conj()).transpose(0,2,1,3)
    queries=u*carrier[:,[-1]].conj()
    return v,queries,carrier[:,-1,1],a,quality
def posterior(P0,observed,temporal_params,penalty=0.):
    """Predictive complex Student law after integrating spatial covariance."""
    K,l,v=temporal_params
    B=P0.transpose(0,2,1).conj()@(K@P0)
    S0=B+penalty*np.eye(S)
    M=l@P0
    C=S0[:,1:,1:]
    inv=np.linalg.inv(C)
    beta=(inv@S0[:,1:,0,None])[:,:,0]
    schur=(S0[:,0,0]-(S0[:,0,1:]*beta).sum(1)).real
    if np.min(schur)<=0.:raise ArithmeticError('singular spatial covariance')
    u=M[:,1:]
    W=inv/v
    def combine(p,q):return np.einsum('ni,nij,nj->n',p,W,q.conj())
    a=combine(observed,observed).real
    b=combine(u,u).real
    c=combine(u,observed)
    measured=np.sum(observed*beta,axis=1)
    center=M[:,0]-np.sum(u*beta,axis=1)
    return dict(a=a,b=b,c=c,measured=measured,center=center,conditional=v*schur,
                mean=M,spatial=S0,correction=beta,prior=v*S0[:,0,0].real)
def radius(profile,multiplier):
    # (o-zM) S^{-1} (o-zM)^*/lambda, for all independent quadrature nodes.
    a=profile['a'][:,None];b=profile['b'][:,None];c=profile['c'][:,None]
    d=a+b*abs(multiplier)**2-2.*(multiplier*c).real
    if np.min(d)<-1.e-7:raise ArithmeticError('negative squared distance')
    return 1.+np.maximum(0.,d)
def condition(y,phase):
    r=radius(y,phase)
    mu=y['measured'][:,None]+phase*y['center'][:,None]
    scale=y['conditional'][:,None]*r
    return mu,scale,-H*np.log(r)
def static(y):
    u,s,logp=condition(y,np.ones((1,1)))
    return np.column_stack([angular(u[:,0],s[:,0]),u[:,0]])
@lru_cache(None)
def gaussian(n):
    t,p=hermgauss(n)
    return np.sqrt(2.)*t,p/np.sqrt(np.pi)
def nodes(mode,m,q,n):
    # Uniform quadrature in the underlying standardized real noise. A
    # narrow peer likelihood can be missed by prior-centered Hermite nodes.
    if n>0:z,w=gaussian(n)
    else:
        size=max(48,int(np.ceil(9.*m*np.sqrt(q)/.035)))*(1-n)
        z=np.linspace(-9.,9.,2*size+1)
        w=np.exp(-.5*z*z);w[[0,-1]]*=.5;w/=w.sum()
    v=np.sqrt(q)*z
    x=None
    if mode in ('band','clock','reverse'):
        y=char(m*v)
        if mode!='band':x=char(v if mode=='clock'else -v)
    elif mode=='radial':y=1.+m*v
    elif mode=='positive':y=np.exp(m*v-.5*m*m*q)
    elif mode=='linear':y=1.+1j*m*v
    elif mode=='complex':
        y=1.+m/np.sqrt(2.)*(v[:,None]+1j*v[None,:]).ravel()
        w=np.outer(w,w).ravel()
    else:raise KeyError(mode)
    return (y[None],None if x is None else x[None],np.log(w))
def isotropic(y,variance,size=129):
    """Collapse a circular Gaussian disturbance of the coherent mean.

    Introduce one scalar precision integral for the conditional t density.
    The complex modulation is then conditionally Gaussian and eliminated.
    """
    a=y['a'];b=y['b'];c=y['c']
    r0=1.+np.maximum(0.,a+b-2.*c.real)
    gap=abs(c-b)**2/np.maximum(b,1.e-30)
    minimum=np.maximum(1.,r0-gap)
    u=np.linspace(0.,1.,size)
    lo=np.log(H/r0)-6.
    hi=np.log(H/minimum)+3.
    t=np.exp(lo[:,None]+(hi-lo)[:,None]*u)
    d=1.+variance*t*b[:,None]
    posterior=1.+variance*t*(c.conj()-b)[:,None]/d
    lp=H*np.log(t)-np.log(d)-t*(minimum[:,None]+gap[:,None]/d)
    lp[:,[0,-1]]-=np.log(2.)
    w=softmax(lp,axis=1)
    mean=y['measured'][:,None]+posterior*y['center'][:,None]
    scale=y['conditional'][:,None]/t+abs(y['center'][:,None])**2*variance/d
    z=.5*abs(mean)**2/scale
    f=mean*(.5*np.sqrt(np.pi/scale))*(i0e(z)+i1e(z))
    return np.column_stack([np.sum(w*f,axis=1),np.sum(w*mean,axis=1)])
def mixture(y,x,m,q,mode,n=0):
    if mode=='complex'and n<=0:return isotropic(y,q*m*m,129 if n==0 else 257)
    u,z,prior=nodes(mode,m,q,n)
    mu,scale,logp=condition(y,u)
    if z is not None:logp-=H*np.log(radius(x,z))
    weights=softmax(logp+prior,axis=1)
    return np.column_stack([(weights*angular(mu,scale)).sum(1),(weights*mu).sum(1)])
def projection(y,x,m,q,k,n=0):
    """Project conditionally onto the matched first-band statistic raised to k.

    The gain is a conditional lower bound for the model's additional
    information before clipping. It is not a real-world guarantee.
    """
    if k not in (1,m)or k>=SHAPE:raise ValueError
    u,z,prior=nodes('clock',m,q,n)
    mu,scale,logp=condition(y,u)
    w=softmax(logp+prior,axis=1)
    val=np.stack([angular(mu,scale),mu],axis=-1)
    avg=np.einsum('nk,nkp->np',w,val)
    r=z**k
    center=np.sum(w*r,axis=1)
    b=x['b']
    cross=np.einsum('nk,nkp->np',w*r.conj(),val-avg[:,None,:])*(b**k)[:,None]
    variance=(b**(2*k))*np.maximum(0.,1.-abs(center)**2)
    for j in range(1,k+1):
        u=comb(k,j)**2*factorial(j)*np.exp(gammaln(SHAPE-j)-gammaln(SHAPE))
        variance+=u*b**(2*k-j)
    innovation=x['c'].conj()**k-b**k*center
    coef=cross/np.where(variance>1.e-25,variance,np.inf)[:,None]
    prediction=avg+coef*innovation[:,None]
    prediction[:,0]=bound(prediction[:,0])
    gain=abs(coef)**2*variance[:,None]
    return prediction,gain
def field(P0,o,profile):
    return posterior(P0,o,profile)
def evaluate(history,current,m,h,seconds,frequency=None,N=4096,n=0,extra=True):
    v,o,rot,a,quality=transform(history,current,m,h,frequency,N)
    g=temporal(h,seconds)
    x=field(v[:,:,:,0],o[:,:,0],g)
    y=field(v[:,:,:,1],o[:,:,1],g)
    Y=v[:,:,:,1];O=o[:,:,1]
    base=static(y)
    out={'trend':base}
    for k,r in enumerate(RATES):
        q=r*seconds/.2*h
        for mode in ('band','clock','reverse','radial','linear','complex'):
            out[f'{mode}{k}']=mixture(y,x,m,q,mode,n)
    if extra:
        out['diag']=np.column_stack([angular(y['mean'][:,0],y['prior'],SHAPE),y['mean'][:,0]])
        for k,label in ((1,'first'),(m,'harmonic')):
            out['projection_'+label]=projection(y,x,m,.001*seconds/.2*h,k,n)[0]
        for j,(tau,q)in enumerate(RELAX):
            p=temporal(h,seconds,tau=tau,strength=q)
            u=field(Y,O,p)
            out['ou'+str(j)]=static(u)
        out['ou_band']=mixture(field(Y,O,temporal(h,seconds,tau=.4,strength=1.)),
                              x,m,.001*seconds/.2*h,'band',n)
    return {k:z*rot[:,None]for k,z in out.items()},(v,o,rot,a,quality,x,y)
