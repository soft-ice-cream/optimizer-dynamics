"""Matrix boundary correction for the crossover K*tau = O(1).

No neural weights or tuning. Only the fixed teacher parameters, the shared flag
and the observed waveforms determine the control. Label scoring always uses
the nonlinear bounded simulator. Standard clock entries repeat within a period.
"""
from common import np
from period_shift import S,TAU,mask,drift
from period_tangent_bound import resonant_speed
from period_flow_fast_bounded import parts
from counterexample_taper import shrink

def geometry(data,m):
    x=(data[0]-1j*data[1])/np.sqrt(2.)
    r=drift(x[:,None,:],m)[:,0]
    hot=np.sqrt(2.)*np.max(abs(x),axis=1)>4.
    if hot.any():
        from counterexample_window import saturated
        phi=2.*np.pi/S*np.arange(S)[None,:,None]*np.array([1,m])[None,None,:]
        carrier=np.exp(1j*phi)
        q=np.sqrt(2.)*(carrier*x[hot,None,:]).real
        g,d=saturated(q)
        f=np.stack([m*g[...,0]**(m-1)*d[...,0]*g[...,1],g[...,0]**m*d[...,1]],axis=-1)
        r[hot]=1j/np.sqrt(2.)*(carrier.conj()*f).mean(axis=1)
    R=np.stack([r.real,r.imag],-1).reshape(-1,4)
    a=1j*data[5]*x
    A=np.zeros((len(x),4,2))
    A[:,0::2,0]=a.real
    A[:,1::2,0]=a.imag
    both=mask(data)
    A[~both,2:,1]=A[~both,2:,0]
    A[~both,2:,0]=0.
    D=np.repeat(data[2]*data[3],2,axis=1)
    sig=np.repeat(data[6],2,axis=1)
    C=A@A.swapaxes(-2,-1)+D[:,:,None]*np.eye(4)
    return R,A,D,C,sig,both

def frozen(data,m,tau=TAU):
    """Return normalized clock direction and its large-K limit, within-cycle / sqrt(h)."""
    K=data[7].shape[1]
    R,A,D,C,sig,both=geometry(data,m)
    values,U=np.linalg.eigh(C/(sig[:,:,None]*sig[:,None,:]))
    if not np.all(values>0.):raise ArithmeticError('nonpositive angular covariance')
    W=U/sig[:,:,None]
    a=np.einsum('nij,nil->njl',W,A)
    b=np.einsum('nij,ni->nj',W,R)/values
    amp=a*b[:,:,None]
    t=np.arccosh(1.+.5*tau/K*values)[:,None,:]
    x=t*(np.arange(K)[None,:,None]+.5)
    r=t*(K+.5)
    alpha=np.expm1(x-r)*np.expm1(-x-r)/(1.+np.exp(-2.*r))
    v=alpha@amp
    base=amp.sum(1)
    v[both,:,1]=v[both,:,0]
    base[both,1]=base[both,0]
    return v,base

def coefficients(data,m,y,tau=TAU):
    K=y.shape[1]
    scale=np.sqrt(tau/(K*S))
    velocity=resonant_speed(data,m,y,tau)
    # Independent clocks reduce exactly to scalar tapers evaluated at the initial state.
    taper=shrink(data,tau,'energy',half=False)
    value=taper*velocity
    both=mask(data)
    if np.any(both):
        subset=tuple(x[both] for x in data)
        frozen_v,base=frozen(subset,m,tau)
        value[both]+=scale*(frozen_v-taper[both]*base[:,None,:])
    return value

def direction(data,m,y,tau=TAU):
    return np.broadcast_to(coefficients(data,m,y,tau)[...,None],data[8].shape).copy()

def labels(data,m,theta,tau=TAU):
    y,raw,heat,basis,peak=parts(data,m,theta,tau)
    v=coefficients(data,m,y,tau)
    correction=np.einsum('nki,nki->n',basis,v)
    return y,dict(path=raw,force=heat,clock=raw+correction,force_clock=heat+correction),peak
