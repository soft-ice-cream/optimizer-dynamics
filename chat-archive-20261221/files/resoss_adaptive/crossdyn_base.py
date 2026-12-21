"""Compact reference grid for a neural residual of the nuisance mixture."""
from crossdyn_spec import *
from scipy.special import softmax,logsumexp
from functools import lru_cache

@lru_cache(None)
def grid(nodes):
    x,w=np.polynomial.legendre.leggauss(nodes)
    return x,np.log(.5*w)

def leg(theta):
    return np.stack([theta,.5*(3.*theta**2-1.)],axis=-1)

def energy(theta,coef):
    a,b,h=coef.transpose(2,0,1)
    t=theta[:,None,:]
    return logsumexp(a[:,:,None]+t*(b[:,:,None]-.5*t*h[:,:,None]),axis=1)

def reference(y,law,theta=None,orders=(2,2,3,3),nodes=48,batch=128):
    import crossdyn_quadrature as q
    params=q.grid(orders)
    x,w=grid(nodes)
    full=[];sub=[];at=[]
    for i in range(0,len(y),batch):
        sl=slice(i,i+batch)
        c=q.likelihood(y[sl],law,params)
        logweight=energy((x*AMP)[None,:],c)+w
        center=logsumexp(logweight,axis=1,keepdims=True)
        full.append(logweight-center)
        if theta is not None:
            p=.5*(1.+theta[sl,None]/AMP)
            sub.append(energy(AMP*((1.+x)*p-1.),c)+w-center)
            at.append((energy(theta[sl,None],c)-center)[:,0])
    z=np.concatenate(full)
    if theta is None:return z
    return z,np.concatenate(sub),np.concatenate(at)

def correct(theta,ref,c):
    base,sub,at=ref
    x,_=grid(base.shape[1])
    p=.5*(theta/AMP+1.)
    full=base+c@leg(x).T
    Z=logsumexp(full,axis=1)
    gain=at+(c*leg(theta/AMP)).sum(1)-Z
    left=leg((x+1.)*p[:,None]-1.)
    pit=p*np.exp(logsumexp(sub+np.einsum('bni,bi->bn',left,c),axis=1)-Z)
    mu=AMP*(softmax(full,axis=1)@x)
    return np.column_stack([gain,pit,mu])

def check():
    from crossdyn_plan import path,CACHE
    import crossdyn_quadrature as q
    rows=[]
    for law in LAW:
        for u in range(3):
            d=load(path(CACHE,law,u,True))['test']
            y=d['obs'][:128];theta=d['theta'][:128]
            full=reference(y,law,theta)
            z=correct(theta,full,np.zeros((len(y),2)))
            ref=q.assess(y,theta,law)
            x=np.random.default_rng(1806000000+u).uniform(-2.,2.,size=(len(y),2))
            co=q.likelihood(y,law)
            co[:,:,1]+=x[:,0,None]/AMP
            co[:,:,2]-=3.*x[:,1,None]/AMP**2
            res=correct(theta,full,x)
            pred=q.score(theta,co,96)
            err=max(abs(z-ref).max(),abs(res-pred).max())
            if err>1.e-7:raise ArithmeticError('Reference-grid inconsistency')
            rows.append(dict(law=law,u=u,error=err))
    save('crossdyn_reference_check',rows)
    print('Reference grid error',max(u['error'] for u in rows))
if __name__=='__main__':check()
