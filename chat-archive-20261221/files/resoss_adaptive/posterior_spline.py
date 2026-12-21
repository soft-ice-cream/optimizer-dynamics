"""Conditional scalar rational-quadratic spline CDF on the unit prior interval.
Reference for the transform: Durkan et al., Neural Spline Flows, NeurIPS 2019.
"""
from common import *
from scipy.special import softmax
BINS=8
FLOOR=.003
D0=np.log(np.expm1(.99))
def indices():
    return np.concatenate([np.arange(BINS)[::-1],BINS+np.arange(BINS)[::-1],2*BINS+np.arange(BINS+1)[::-1]])
def numpy(c,t):
    a,b,d=np.split(c,[BINS,2*BINS],axis=-1)
    w=FLOOR+(1.-BINS*FLOOR)*softmax(a,axis=-1)
    h=FLOOR+(1.-BINS*FLOOR)*softmax(b,axis=-1)
    d=.01+np.logaddexp(d+D0,0.)
    more=t.ndim>1
    if not more:t=t[:,None]
    x=np.column_stack([np.zeros(len(c)),np.cumsum(w,axis=1)])
    y=np.column_stack([np.zeros(len(c)),np.cumsum(h,axis=1)])
    j=(t[:,:,None]>=x[:,None,1:-1]).sum(-1);i=np.arange(len(t))[:,None]
    left=x[i,j];low=y[i,j]
    w=w[i,j];h=h[i,j]
    p=d[i,j];q=d[i,j+1]
    r=h/w
    v=np.clip((t-left)/w,0.,1.)
    u=1.-v
    den=r+(p+q-2*r)*u*v
    cdf=low+h*(r*v*v+p*v*u)/den
    dens=r*r*(q*v*v+2*r*u*v+p*u*u)/den**2
    return (np.log(dens),cdf) if more else (np.log(dens[:,0]),cdf[:,0])
def torch_ll(c,t):
    import torch
    a,b,d=torch.split(c,[BINS,BINS,BINS+1],dim=1)
    w=FLOOR+(1.-BINS*FLOOR)*a.softmax(dim=1)
    h=FLOOR+(1.-BINS*FLOOR)*b.softmax(dim=1)
    der=.01+torch.nn.functional.softplus(d+D0)
    right=torch.cumsum(w,dim=1)
    j=(t[:,None]>=right[:,:-1]).sum(dim=1)
    i=torch.arange(len(c),device=c.device)
    width=w[i,j]
    r=h[i,j]/width
    p=der[i,j];q=der[i,j+1]
    v=torch.clamp(1.+(t-right[i,j])/width,0.,1.)
    u=1.-v
    den=r+(p+q-2*r)*u*v
    return 2.*(torch.log(r)-torch.log(den))+torch.log(q*v*v+2.*r*v*u+p*u*u)
def check():
    import torch
    torch.set_num_threads(1)
    g=np.random.default_rng(1630100000)
    c=g.normal(size=(512,3*BINS+1))*.6
    t=g.uniform(.002,.998,len(c))
    a,b=numpy(c,t)
    v=torch_ll(torch.from_numpy(c),torch.from_numpy(t)).numpy()
    h=2.e-6
    z=(-numpy(c,t+2*h)[1]+8*numpy(c,t+h)[1]-8*numpy(c,t-h)[1]+numpy(c,t-2*h)[1])/(12*h)
    p,q=numpy(c[:,indices()],1.-t)
    i,j=numpy(0.*c,t)
    err=dict(train=abs(a-v).max(),density=abs(z/np.exp(a)-1).max(),sign=abs(p-a).max(),
        mirror=abs(b+q-1.).max(),identity=max(abs(j-t).max(),abs(i).max()))
    print(err)
    assert max(err.values())<1.e-6
    record('posterior_spline_check',err)
if __name__=='__main__':check()
