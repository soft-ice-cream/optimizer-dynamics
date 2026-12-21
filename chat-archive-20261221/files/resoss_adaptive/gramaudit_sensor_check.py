"""Independent checks of exact finite sensor moments at the weak-signal edge."""
from common import np,save
from period_core import quadrature, S
from readrisk_core import response, context, feature
from gramaudit_sensor_prior import spectral, distributions
from gramaudit_moments import contrasts, SIG_LO, SIG_HI
from gramaudit_anti import clipped

SEED=3189600000


def tangent(m,K,x):
    # Derivative of the deterministic microstep recurrence, divided by b
    # before taking lambda to zero. The common periodic offset is never used.
    c=np.cos(2.*np.pi*np.array([1.,m])/S)
    s=np.sin(2.*np.pi*np.array([1.,m])/S)
    q=x.real*np.sqrt(2.)
    p=-x.imag*np.sqrt(2.)
    dq=np.zeros_like(q)
    dp=np.zeros_like(p)
    co=quadrature(m)
    w=co[:,0]+1j*co[:,1]
    y=np.zeros((len(x),K,2),complex)
    ty=np.zeros_like(y)
    for j in range(K):
        for k in range(S):
            y[:,j]+=w[:,k]*q
            ty[:,j]+=w[:,k]*dq
            force=np.column_stack([m*q[:,0]**(m-1)*q[:,1],q[:,0]**m])
            du=dp-(.5 if j==0 and k==0 else 1.)*force/(S*K**1.5)
            dq,dp=c*dq+s*du,c*du-s*dq
            q,p=c*q+s*p,c*p-s*q
    exact=contrasts(K)[0][None,:,None]*response(x,m)[:,None,:]
    return np.max(abs(y-x[:,None,:])),np.max(abs(ty-ty.mean(1,keepdims=True)-exact))


def conditional(m,K,key,setting):
    rng=np.random.default_rng(key)
    x=np.sqrt(rng.uniform(.45,1.85,2))*np.exp(2j*np.pi*rng.uniform(size=2))
    sig=np.array([.019,.157])
    s=sig**2
    mu=(rng.standard_normal(2)+1j*rng.standard_normal(2))/np.sqrt(K)
    rate,a=spectral(K)
    v=rng.exponential(size=(K-1,2))
    v*=np.array(setting)/(rate@v)
    raw=s*(rate@v)
    den=clipped(raw)
    # Integrate products of mode phases using pairwise Fourier orthogonality.
    # All sample means, energies and sensor variance estimates are fixed.
    count=4*K+1
    idx=np.arange(1,K)
    freq=np.arange(1,2*K-1).reshape(1,K-1,2)
    phase=2j*np.pi*np.arange(count)[:,None,None]*freq/count
    c=np.sqrt(2./K)*np.cos(np.pi*idx[:,None]*(np.arange(K)+.5)/K)
    z=np.sqrt(2.*v)[None,:,:]*np.exp(phase)
    e=np.einsum('vj,nvl->njl',c,z)
    y=x[None,None,:]+sig*(e+mu)
    R=response(x[None,:],m)[0]
    alpha=contrasts(K)[0]
    dy=np.broadcast_to(alpha[None,:,None]*R[None,None,:],y.shape)
    Z,dZ=feature(y,m,dy)
    q0=x+mu*sig
    q=q0/np.maximum(1.,abs(q0)/1.6)
    F=context(q[None,:],den[None,:])[0]
    U=response(q[None,:],m)[0]
    d=(U.conj()*R).real
    hh=(a*a)@v
    kk=(rate*a*a)@v
    V=np.sum(s*hh*abs(U)**2/(den**2))
    M=np.outer(F,F)*V
    u=d*s*kk*(raw==den)/(den**2)
    B=F*((alpha@alpha)*np.sum(d/den)-np.sum(u))
    B[3:]+=.8*(1.-F[3:]**2)*u
    diff=lambda p,q:np.linalg.norm(p-q)/(1.e-14+np.linalg.norm(q))
    return diff(Z.T@Z/count,M),diff(dZ.mean(0),B),np.max(abs(np.mean(abs(np.diff(y,axis=1))**2,axis=1)/4.-raw))


def main():
    rows=[]
    for m in (1,2,3):
        for K in (12,48,192):
            key=SEED+1000*m+K
            rng=np.random.default_rng(key)
            x=np.sqrt(rng.uniform(.45,1.85,(16,2)))*np.exp(2j*np.pi*rng.uniform(size=(16,2)))
            y,dy=tangent(m,K,x)
            sd,fn,grid,pdf=distributions(K)
            rate,a=spectral(K)
            change=np.array([.03,.2,1.,5.])
            freq=1.+change[:,None]*rate
            expected=np.exp(-np.log(freq).sum(1))[:,None]*np.stack([
                np.ones(len(change)),(1./freq)@(a*a),(1./freq)@(a*a*rate)],1)
            mask=(1.+grid*sd)>0.
            observed=np.exp(-change[:,None]*(1.+grid[None,mask]*sd))@pdf[mask]*64./len(grid)
            laplace=np.max(abs(observed/expected-1.))
            for j,setting in enumerate(((1.,1.),(.7,1.3),(.6,.9),(1.3,1.4))):
                u,v,w=conditional(m,K,key+10000*(j+1),setting)
                row=dict(m=m,K=K,seed=key,setting=str(setting),trajectory=y,tangent=dy,
                         Gram=u,B=v,variance=w,laplace=laplace)
                assert max(y,dy,u,v,w,laplace)<1.e-8,row
                rows.append(row)
    save('gramaudit_sensor_local',rows)
    print({k:max(q[k]for q in rows)for k in ('trajectory','tangent','Gram','B','variance','laplace')})


if __name__=='__main__':main()
