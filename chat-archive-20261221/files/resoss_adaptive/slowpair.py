"""Exactly centered neural-gradient controls from a coupled Gaussian experiment.

Parameter labels are dimensionless. The six possible values, including +/-t,
are obtained by a random orthonormal-coordinate construction on the unit sphere.
The finite latent grid always contains the nuisance variables of the true draw.
"""
from common import *
import mixture_limit as mix
from posterior_gate import AMP
from scipy.special import softmax
from period_core import njit
from functools import lru_cache

def product_cdf(z):
    a,b=.18,.75
    lo,hi=.055,.22
    y=np.clip(np.asarray(z),a*lo,b*hi)
    k=np.clip(y/hi,a,b)
    r=np.clip(y/lo,a,b)
    return np.clip(((k-a)*(hi-lo)+y*np.log(r/k)-lo*(r-k))/((b-a)*(hi-lo)),0.,1.)
def product_icdf(p):
    x=np.zeros_like(p)+.18*.055
    y=np.zeros_like(p)+.75*.22
    for i in range(48):
        z=.5*(x+y)
        t=product_cdf(z)
        x,y=np.where(t<p,z,x),np.where(t<p,y,z)
    return .5*(x+y)
def grid_orbit(x,n):
    if n<1:raise ValueError('At least one offset')
    return np.mod(x[...,None]+np.arange(n)/n,1.)
def thermal_orbit(D,n):
    if n==1:return D[...,None]
    A=grid_orbit(product_cdf(D),n)
    x=product_icdf(A)
    x[...,0]=D
    return x
@lru_cache(None)
def indices(order,speeds,clocks):
    return np.stack([a.ravel()for a in np.indices((order,order,speeds,clocks))],1)
def orbit(D,nu,shared,order=2,speeds=3,clocks=2):
    if clocks not in (1,2):raise KeyError(clocks)
    x=thermal_orbit(D,order)
    v=.5+1.25*grid_orbit((nu[:,0]-.5)/1.25,speeds)
    v[:,0]=nu[:,0]
    j=indices(order,speeds,clocks)
    g=shared[:,None].astype(int)^j[:,3]
    return np.stack([x[:,0,j[:,0]],x[:,1,j[:,1]],v[:,j[:,2]]**2,g],axis=-1)
def sphere(t,rng,scheme='sphere'):
    if scheme=='sphere':
        u=rng.uniform(0.,2.*np.pi,len(t))
        y=np.sqrt(np.maximum(1.-t*t,0.))
        return np.column_stack([t,y*np.cos(u),y*np.sin(u)])
    if scheme=='two':return t[:,None]
    if scheme=='iid':return np.column_stack([t,rng.uniform(-1.,1.,(len(t),2))])
    raise KeyError(scheme)
def slopes(K,m,la,x):
    r=mix.averaged(x,m)
    a=(np.arange(K)-.5*(K-1))/K**1.5
    return (AMP*la/np.sqrt(K))*r[:,None,:]*a[None,:,None]
def proxy(x,noise,t,m,la):
    y=noise-noise.mean(1,keepdims=True)+x[:,None,:]
    shift=t[:,None,None]*slopes(noise.shape[1],m,la,x)
    return y+shift,y-shift
def basis(z,x,s,nodes,m,la):
    K=z.shape[1]
    obs,w,d,b,r,R=mix.frame(z,m,la/K,x=x)
    e=mix.evidence(obs,w,d,R,r,s,nodes)
    return e
def conditional(z,x,s,t,candidates,nodes,m,la):
    # Baseline Gaussian likelihood at the common noise. For the + and -
    # branch all residuals are rank-one shifts of that same array.
    K=z.shape[1]
    e=basis(z,x,s,nodes,m,la)
    return conditional_values(e,t,candidates,AMP*la/np.sqrt(K))
def conditional_values(e,t,candidates,scale):
    ll,h,j=e.transpose(2,0,1)
    a=np.concatenate([candidates,-candidates],axis=1)
    def branch(sign):
        q=scale*(a-sign*t[:,None])
        mat=ll[:,:,None]+(h[:,:,None]-.5*j[:,:,None]*q[:,None,:])*q[:,None,:]
        mat-=np.max(mat,axis=(1,2),keepdims=True)
        den=np.exp(mat).sum(1)
        return (den*a).sum(1)/den.sum(1)
    return branch(1.),branch(-1.)
def positive_loss(z,x,s,t,candidates,nodes,m,la):
    p,a=conditional(z,x,s,t,candidates,nodes,m,la)
    return p,a
def control_bundle(d,seed,order=2,speeds=3,clocks=2,scheme='sphere'):
    x=d['x'];z=d['proxy'];s=d['V'];t=d['t']
    m=int(d['m']);la=float(d['la'])
    nodes=orbit(d['D'],d['v'],d['shared'],order,speeds,clocks)
    cand=sphere(t,np.random.default_rng(seed),scheme)
    p,a=conditional(z,x,s,t,cand,nodes,m,la)
    y,z0=proxy(x,z,t,m,la)
    return dict(yp=y,ya=z0,mp=p,ma=a)

def check():
    from modalnet_data import PILOT,pilot_path
    from period_store import load
    r=[]
    rng=np.random.default_rng(3268000000)
    v=rng.uniform(0.,1.,5000)
    cdf=abs(product_cdf(product_icdf(v))-v).max()
    assert cdf<2.e-13
    for i,(K,m,la)in enumerate(PILOT):
        d=load(pilot_path(i))['train']
        d={k:v[:40]if v.ndim else v for k,v in d.items()}
        t=d['t'];x=d['x'];s=d['V']
        a=sphere(t,rng)
        psi=abs((a*a).sum(1)-1.).max()
        nodes=orbit(d['D'],d['v'],d['shared'])
        alias=abs(nodes[:,0]-np.column_stack([d['D'],d['v'][:,0]**2,d['shared']])).max()
        second=orbit(nodes[:,-1,:2],np.sqrt(nodes[:,-1,2:3]),nodes[:,-1,3])
        # The same orbit as a set when a different candidate is the anchor.
        w=rng.normal(size=4)
        orbitdiff=abs(np.sort(nodes@w,axis=1)-np.sort(second@w,axis=1)).max()
        p,b=conditional(d['proxy'],x,s,t,a,nodes,m,la)
        vals=np.concatenate([a,-a],1)
        err=0.
        for y,raw in zip(proxy(x,d['proxy'],t,m,la),(p,b)):
            f=basis(y,x,s,nodes,m,la)
            ll,h,j=f.transpose(2,0,1)
            theta=vals*AMP*la/np.sqrt(K)
            log=ll[:,:,None]+h[:,:,None]*theta[:,None,:]-.5*j[:,:,None]*theta[:,None,:]**2
            post=softmax(log.reshape(len(y),-1),axis=1).reshape(log.shape)
            diff=abs((post.sum(1)*vals).sum(1)-raw).max()
            err=max(err,diff)
        assert max(err,alias,orbitdiff,psi)<1.e-9
        r.append(dict(i=i,K=K,m=m,la=la,cdf=cdf,orbit=orbitdiff,first=alias,sphere=psi,posterior=err))
    save('slowpair_check',r)
    print({k:max(e[k]for e in r) for k in ('cdf','orbit','first','sphere','posterior')})
if __name__=='__main__':check()
