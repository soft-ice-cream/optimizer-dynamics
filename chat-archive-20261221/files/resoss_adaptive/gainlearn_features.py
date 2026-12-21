"""Symmetry-adapted calibration channels, observed trajectories only."""
from common import *
from scipy.special import softmax
from gainlocal import potential
from gainlocal_integral import prepare
from posterior_gate import AMP
from period_core import TAU
def context(y,m,z,p):
    # Mixture at t=0, plus a cheap Gaussian approximation to the mass on the square.
    n,K=y.shape[:2]
    S=z[:,:,1:3]
    H=z[:,:,[3,5]]
    B=z[:,:,4]
    V=3.+H
    det=V.prod(-1)-B**2
    if np.any(det<=0.):raise ArithmeticError('Gaussian tilt')
    a=(V[:,:,::-1]*S-B[:,:,None]*S[:,:,::-1])/det[:,:,None]
    l0=z[:,:,0]
    L=l0+.5*((a*S).sum(2)-np.log(det/9.))
    w=softmax(L,axis=1);r0=softmax(l0,axis=1)
    def mean(v,j=w):return np.einsum('nm,nm...->n...',j,v)
    a0=mean(S,r0);h0=mean(H,r0)
    h=mean(H);s=mean(S);std=np.sqrt(1.+h)
    noise=mean(z[:,:,11:13]);temp=mean(z[:,:,9:11]);v=mean(z[:,:,7])
    flag=z[:,:,8]
    prob=mean(flag)
    g=mean(a)
    aa=mean(a*a)-g*g
    C=mean(B);r=p['r']
    psi=p['phase'][:,:,1]-m*p['phase'][:,:,0]
    phase=np.exp(1j*psi)
    sign=np.array([[-1.,1.]])
    amp=2.**(-.5*(m+1))*np.stack([m*r[:,:,0]**(m-1)*r[:,:,1],r[:,:,0]**m],axis=-1)
    grad_r=amp*phase.imag[:,:,None]*sign
    grad_a=amp*phase.real[:,:,None]/r
    mag=p['obs'][:,:,::2];angle=p['obs'][:,:,1::2]
    grad=grad_r/r
    dr=np.diff(mag,axis=1);dw=np.diff(angle,axis=1)
    step=dw[:,:,1]-m*dw[:,:,0]
    wrap=np.angle(np.exp(1j*step))
    av=lambda x:.5*(x[:,:-1]+x[:,1:])
    mid=lambda x:x.mean(1)
    log=lambda x:np.log(np.maximum(1.e-10,x))
    normal=lambda x:x/(np.sqrt(mid(x*x))[:,None,:]+.05)
    def modes(*cols):
        return np.stack([np.broadcast_to(x[:,None]if np.ndim(x)==1 else x,s.shape) for x in cols],axis=2)
    r0z=mag[:,0];spread=np.sqrt(noise+.02**2)
    edge=(np.logaddexp(0.,1.5*(np.sqrt(.45)-r0z)/spread)-np.logaddexp(0.,1.5*(r0z-np.sqrt(1.85))/spread))
    send=s/std
    q=np.minimum(5.,1./np.maximum(1.e-4,prob*(1.-prob)))
    diff=mean((flag-prob[:,None])[:,:,None]*a)*q[:,None]
    freq=np.array([1.,m])[None]
    rel=mid(phase)
    rate=temp+m**2*v[:,None]*(1.-prob[:,None])
    f=mean((S-s[:,None,:])*(H-h[:,None,:]))/(1.+h)**1.5
    radial=mid(normal(av(grad_r))*dr)
    tang=mid(normal(av(grad_a))*dw)
    comb=mid(normal(av(grad_a))*wrap[:,:,None])
    early=grad[:,0]
    coarse=(mag[:,-1]-mag[:,0])*mid(grad)
    shared=mean(flag[:,:,None]*a)
    odd=modes(g,send,s/(1.+h),s/std-a0/np.sqrt(1.+h0),f,shared,diff,mid(grad),
         early,grad[:,-1],edge*early,radial,tang,comb,coarse,rel.real[:,None]*mid(dw),g[:,::-1],send[:,::-1],
         mean((a-g[:,None,:])**3),mid(grad_a),mid(grad_a)*mid(wrap)[:,None])
    var=mean((H-h[:,None,:])**2)
    detfrac=C/np.sqrt((1.+h).prod(1))
    info=modes(np.ones_like(s),np.log1p(h),h/(1.+h),send**2,g**2,aa,
               var/(1.+h)**2,edge*edge,mid(amp*amp),mid(grad_r**2))
    cross=modes(detfrac,g*g[:,::-1],C,send*send[:,::-1],mean(a.prod(2)),prob,1.-prob,rel.real**2,rel.imag**2)
    even=modes(log(1.+h),log(1.+h0),C,detfrac,prob,v,log(noise),log(temp),log(rate),
               r[:,0],r[:,-1],mid(r),r[:,-1]-r[:,0],np.std(mag,axis=1),
               p['sensor'],log(mid(dr**2)),log(mid(dw**2)),log(mid(wrap**2)),mid(dw)**2,
               edge,send**2,g**2,aa,diff**2,rel.real**2,rel.imag**2,rel.real*rel.imag,
               mid(np.cos(2.*psi)),mid(np.sin(2.*psi)),np.log1p(h[:,::-1]),g[:,::-1]**2,
               np.log(noise[:,::-1]),mid(r)[:,::-1],sign)
    return dict(odd=odd,even=even,info=info,cross=cross)
def features(y,m,tau=TAU,**kw):
    z,p=potential(y,m,tau,**kw)
    return dict(z=prepare(z),**context(y,m,z,p))
def check():
    from gainlocal_dev import paths
    rr=[]
    for m in (1,2,3):
        y,t=paths(m,384,3400000000+m*100000)
        z=features(y,m)
        q=features(y*np.array([1.,-1.]),m)
        q['z'][:,:,1:3]*=-1.;q['odd']*=-1.
        r={k:abs(z[k]-q[k]).max()for k in z}
        rr.append(dict(m=m,**r))
        print(m,{k:v.shape for k,v in z.items()},r)
        assert max(r.values())<2.e-9
    save('gainlearn_features_check',rr)
if __name__=='__main__':check()
