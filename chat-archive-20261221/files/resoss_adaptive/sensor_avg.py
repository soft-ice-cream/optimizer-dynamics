"""Observation-aware averaged simulator. The raw input is one real displacement mixture."""
from common import *
from systems import params,low_independent,low_path
P=16
CARRIER=np.exp(2j*np.pi*np.arange(P)[:,None]*np.array([1.,2.])/P)
BASIS=CARRIER.conj()*np.sqrt(2.)/P
def draw(n,s,eps,lam,law='triple',stress=False,view='single'):
    p=params(n,s,stress)
    k=np.random.default_rng(s+8).uniform(.28,.96,n)*np.random.default_rng(s+9).choice([-1.,1.],n)*lam
    w,r=low_independent(p,s+1,eps/P,P*12-1)
    obs=np.random.default_rng(s+2).standard_normal((n,12,P))*np.sqrt(P)*p['sigma'][:,0,None,None]
    signs={'triple':(1.,-1.,0.),'pair':(1.,0.),'on':(1.,),'off':(0.,)}[law]
    out=[]
    for sign in signs:
        p['kappa']=k*sign
        p['nonlinear'][:]=(sign!=0.)
        z=low_path(p,w,r,eps/P,'avg').reshape(n,12,P,2)
        y=np.sqrt(2.)*(z*CARRIER).real.sum(-1)+obs
        if view=='single':out.append(y@BASIS)
        elif view=='raw':out.append(y)
        elif view=='ideal':out.append(z[:,:,P//2]+obs@BASIS)
        else:raise KeyError(view)
    return np.stack(out,1)
def data(n,s,eps,lam,law,view='single'):
    t=[]
    for j in range(0,n,512):t.append(draw(min(n-j,512),s+100*(j//512),eps,lam,law,view=view))
    return np.concatenate(t)
def verify():
    s=780000000
    x=data(64,s,.06,1.,'triple')
    y=data(64,s,.06,1.,'triple','raw')
    q=data(64,s,.06,0.,'triple')
    v=max(abs(y@BASIS-x).max(),abs(q-q[:,:1]).max(),abs(x[:,2]-q[:,0]).max())
    assert v<1.e-11
    print(v)
    record('sensor_average_check',dict(error=v))
if __name__=='__main__':verify()
