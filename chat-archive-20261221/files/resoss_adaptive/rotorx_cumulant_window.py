"""Finite-window test of the fourth-order decomposition for a Brownian rotor."""
from rotorx_cumulant import *
from numpy.polynomial.legendre import leggauss
from functools import lru_cache
@lru_cache(None)
def rule(n):
    a,w=leggauss(n)
    return .5*(a+1.),w*.5
def window(q,beta,samples=0):
    """Continuous rectangular frame, or midpoint samples within each frame."""
    alpha=.5*q
    if samples:
        u=(np.arange(samples)+.5)/samples-.5
        D=abs(np.exp((alpha+1j*beta)*u).mean())**2
        F=np.mean(np.exp(alpha*abs(u[:,None]-u))*np.cos(beta*(u[:,None]+u)))
    else:
        r,w=rule(80)
        factor=2.*w*(1.-r)*np.sinc(beta*(1.-r)/np.pi)
        D=np.sum(factor*np.cosh(alpha*r))
        F=np.sum(factor*np.exp(alpha*r))
    L=(beta-np.sin(beta))/(2.*beta*(1.-np.cos(beta)))if beta else 1./6.
    x=np.exp(-q)
    g=.5*D*F*x**3*(-np.expm1(-2.*q))
    t=D*(D-F)*x**3
    return dict(D=D,F=F,gap=g,pseudo=t,window=g+6.*t,ratio=-t/g,limit=L)
def covariance(q,beta,samples,l,k):
    """Directly sum all sample quadruples and use the Brownian covariance."""
    y=(np.arange(samples)+.5)/samples-.5
    times=np.indices((samples,)*4).reshape(4,-1)
    t=y[times]+np.array([k+l,k-l,k+k,0])[:,None]
    s=np.array([1.,1.,-1.,-1.])
    v=np.einsum('i,j,ijq->q',s,s,np.minimum(t[:,None,:],t[None,:,:]))
    return np.exp(1j*beta*(s@t)-.5*q*v).mean()
def expected(x,q,l,k):
    a,b=x['D'],x['F']
    return (a*a if l else a*b)*np.exp(-q*(k-l))
def check():
    rows=[];quadrature=[]
    for q in (.000001,.0001,.001,.01,.05,.1,.25,.5,1.,2.):
        for beta in (0.,.4,1.5,np.pi):
            u=window(q,beta)
            if not 1./6.-1.e-8<=u['ratio']<=1.+1.e-8 or u['window']>1.e-10:raise ArithmeticError(u)
            rows.append(dict(q=q,beta=beta,**u))
            if q in (.0001,.05,1.):
                for samples in (2,5,9):
                    model=window(q,beta,samples)
                    err=max(abs(covariance(q,beta,samples,l,k)-expected(model,q,l,k))
                            for l,k in (*DESIGNS,(0,1),(0,3),(0,5)))
                    if err>1.e-11:raise ArithmeticError(err)
                    quadrature.append(dict(q=q,beta=beta,samples=samples,error=err,**model))
    print('window exact',max(r['error']for r in quadrature),flush=True)
    write('cumulant_window',rows)
    write('cumulant_quadrature',quadrature)
def simulate(n=24576,samples=16):
    rows=[]
    for j,(q,beta)in enumerate(((.025,.2),(.1,1.5),(.15,np.pi))):
        seed=2314400201+j
        rng=np.random.default_rng(seed)
        trials=[]
        for sl in parts(n,768):
            N=sl.stop-sl.start
            u=np.cumsum(rng.normal(size=(N,H*samples)),axis=1)*np.sqrt(q/samples)
            x=u+beta*(np.arange(H*samples)+.5)/samples
            a=char(x).reshape(N,H,samples).mean(-1)
            # Row-specific phase and correlated colored proper additive noise.
            z=char(rng.uniform(-np.pi,np.pi,size=(N,4,1)))*a[:,None,:]
            w=.04*(rng.normal(size=(N,H+4))+1j*rng.normal(size=(N,H+4)))
            z+=np.stack([w[:,i:i+H]for i in range(4)],axis=1)
            trials.append({k:v.mean(1)for k,v in measures(z).items()})
        u=mixed(trials)
        goal=window(q,beta,samples)
        for k in ('gap','pseudo','window'):
            z=u[k];se=z.std(ddof=1)/np.sqrt(n)
            rows.append(dict(q=q,beta=beta,samples=samples,n=n,key=k,seed=seed,
                 expected=goal[k],mean=z.mean(),se=se,z=(z.mean()-goal[k])/se))
    high=max(abs(r['z'])for r in rows)
    if high>5.:raise ArithmeticError(high)
    write('cumulant_window_simulation',rows)
    print('window |z|',high,flush=True)
if __name__=='__main__':check();simulate()
