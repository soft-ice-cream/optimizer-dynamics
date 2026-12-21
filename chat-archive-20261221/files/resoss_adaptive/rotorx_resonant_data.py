"""Controlled two-order records for fourth-order cross-phase diagnostics."""
from rotorx_resonant import *
from rotorx_pair import gaussian,ar
from numpy.polynomial.legendre import leggauss
LAW=('white','colored','window','jitter','improper','decoy','silent')
def spec(u,q,m,sign,kind):
    u=np.asarray(u)
    slope=.82*sign*u
    if kind=='plus':rho=np.ones_like(u)
    elif kind=='minus':rho=-np.ones_like(u)
    elif kind=='zero':rho=np.zeros_like(u)
    elif kind=='positive':rho=.5+.4*sign*u
    elif kind=='mixed':rho=slope
    else:raise ValueError(kind)
    return np.column_stack([np.full_like(u,q),np.full_like(u,q*m*m),rho*q*m])
def model(n,m,rng,q,noise,law,sign=1,kind='mixed',p=4,h=H,controls=None,expose=False):
    if law not in LAW or not 0.<=q or not 0.<=noise:raise ValueError
    u=rng.uniform(-1.,1.,n)if controls is None else np.asarray(controls,float)
    param=spec(u,q,m,sign,kind)
    v_x,v_y,c=param.T
    rho=(c/(m*q))if q>0. else np.zeros(n)
    rate=(.2 if law=='window'else 1.6)*rng.uniform(-1.,1.,n)
    count=6 if law=='window'else 1
    drift=rate[:,None]*(np.arange(h*count)+.5)/count
    heat=rng.normal(size=(n,h*count));v=rng.normal(size=heat.shape)
    left=np.sqrt(v_x[:,None]/count)*heat
    right=np.sqrt(v_y[:,None]/count)*(rho[:,None]*heat+np.sqrt(np.maximum(0.,1.-rho[:,None]**2))*v)
    def carrier(theta):
        z=char(theta+rng.uniform(-np.pi,np.pi,size=(n,1)))
        return z.reshape(n,h,count).mean(2)
    phi=carrier(drift+np.cumsum(left,1))
    psi=carrier(m*drift+np.cumsum(right,1))
    if law=='jitter':
        z=rng.normal(size=(n,h))
        z1=rng.normal(size=(n,h))
        phi*=char(.12*z)*(1.+.18*z1)
        psi*=char(.12*m*z)*(1.-.22*z1)
    if law in ('silent','decoy'):
        phi[:]=0.;psi[:]=0.
    a=char(rng.uniform(-np.pi,np.pi,size=(n,p)))/np.sqrt(p)
    b=char(rng.uniform(-np.pi,np.pi,size=(n,p)))/np.sqrt(p)
    x=phi[...,None]*a[:,None];y=psi[...,None]*b[:,None]
    # The Gaussian contamination has the same distribution for both signs.
    # In the colored cases its level is correlated with the observable.
    zeta=noise*(1.+.4*u)if law!='white'else np.full(n,noise)
    e=gaussian(rng,(n,h,p));f=gaussian(rng,(n,h,p))
    if law=='white':
        nx=e/np.sqrt(p);ny=f/np.sqrt(p)
    else:
        common=ar(rng,np.full(n,.78),h)
        shared=common.conj()if law in ('improper','silent')else common
        nx=.5*e/np.sqrt(p)+common[...,None]*a[:,None]
        ny=.5*f/np.sqrt(p)+shared[...,None]*b[:,None]
    obs=(x+zeta[:,None,None]*nx,y+zeta[:,None,None]*ny)
    if expose:
        return u,*obs,dict(x=x,y=y,zeta=zeta,param=param,rate=rate,count=count)
    return u,*obs
@lru_cache(None)
def offsets(count):
    t=(np.arange(count)+.5)/count
    a,b,c,d=np.meshgrid(t,t,t,t,indexing='ij')
    return (b-a).ravel(),(d-c).ravel(),(1.+d-a).ravel()
def ideal(rate,v,w,c,m,count=1):
    # Disjoint integration windows cover the endpoints of both bands.
    if count==1:return np.exp(-m*v-w)*np.expm1(c)
    x,y,z=offsets(count)
    out=[]
    for sl in parts(len(v),192):
        e=char(rate[sl,None]*(x-m*y))
        mass=np.exp(-.5*(v[sl,None]*(2.*m+x)+w[sl,None]*(2.+y)))
        out.append(np.mean(e*mass*np.expm1(c[sl,None]*z),axis=1))
    return np.concatenate(out)
def target(u,q,m,sign,kind,law):
    par=spec(u,q,m,sign,kind)
    if law in ('silent','decoy'):return np.zeros(len(u))
    if law=='window':
        x,w=leggauss(24)
        t=np.repeat(par,len(x),axis=0)
        z=ideal(np.tile(.2*x,len(u)),*t.T,m,6)
        return z.real.reshape(len(u),len(x))@(w/2.)
    val=np.exp(-m*par[:,0]-par[:,1])*np.expm1(par[:,2])
    if law=='jitter':val*=np.exp(-.12**2*(1.+m*m))
    return val
def contractions(m,h=H,mode='proper'):
    def term(l,k,d):
        a,b=((l-k-d,-d)if mode=='proper'else(l-d,-k-d))
        return .78**(abs(a)+abs(b))
    result=[]
    for t,p,d in designs(m,h):
        def cov(l,k):
            return term(l,k,-1)-term(l,k,d)-term(l,k,-1-p)+term(l,k,d-p)
        result.append((cov(2*m,2),cov(2*m-2,0)))
    return np.tile(np.asarray(result),(2,1))
def reference(info,m,law):
    v,w,c=info['param'].T
    z=ideal(info['rate'],v,w,c,m,info['count']).real
    if law in ('silent','decoy'):z=np.zeros_like(z)
    if law=='jitter':z*=np.exp(-.12**2*(1.+m*m))
    B=contractions(m,mode='improper'if law in ('improper','silent')else'proper')
    alpha=info['zeta']**4
    if law=='white':alpha=np.zeros_like(alpha)
    w=design_weight(m)[0]
    return dict(uniform=z+alpha*np.mean(B[:,0]-B[:,1]),physical=z+alpha*(w@(B[:,0]-B[:,1])),
              uncorrected=z+alpha*np.mean(B[:,0]),control=alpha*np.mean(B[:,1]))
