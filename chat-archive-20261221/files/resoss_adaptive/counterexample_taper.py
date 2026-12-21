"""Small-slow-time safeguard via the scalar inverse of the frozen endpoint covariance."""
from common import np
from period_shift import S,TAU,mask
from period_tangent_bound import resonant_speed
from period_flow_fast_bounded import parts

def shrink(data,tau=TAU,kind='energy',half=True):
    K=data[7].shape[1]
    speed=data[5]
    s2=data[6]**2
    D=data[2]*data[3]
    a2=speed**2*(data[0]**2+data[1]**2)/2.
    S2=mask(data)
    # Local angle-channel variance divided by observation variance.
    r=D/s2
    if kind=='energy':r=r+a2/s2
    elif kind=='thermal':pass
    elif kind=='rms':r=r*np.sqrt(1.+a2/D)
    else:raise ValueError(kind)
    r[S2]=r[S2].mean(-1,keepdims=True)
    z=np.arccosh(1.+.5*tau/K*r)[:,None,:]
    e=(np.arange(K)[None,:,None]+.5)*z
    t=(K if half else K+.5)*z
    # Form 1 - cosh(e)/cosh(t) stably for both short and long records.
    return np.expm1(e-t)*np.expm1(-e-t)/(1.+np.exp(-2.*t))

def direction(data,m,y,tau=TAU,kind='energy',half=True):
    v=resonant_speed(data,m,y,tau)
    a=shrink(data,tau,kind,half)
    return np.broadcast_to((a*v)[...,None],data[8].shape).copy()

def labels(data,m,theta,tau=TAU,kind='energy',half=True):
    y,raw,heat,coef,peak=parts(data,m,theta,tau)
    v=resonant_speed(data,m,y,tau)
    s=shrink(data,tau,kind,half)
    clock=np.einsum('nki,nki,nki->n',v,s,coef)
    return y,dict(path=raw,force=heat,clock=raw+clock,force_clock=heat+clock),peak
