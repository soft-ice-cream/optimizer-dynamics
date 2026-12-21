"""True nonlinear labels versus a DCT proxy and two observable projections."""
from common import np,save
from period_core import S,draws
from origin import labels
from scipy.fft import dct

def frozen_obs(d,m,tau):
    x=(d[0]-1j*d[1])/np.sqrt(2.)
    omega=2*np.pi*np.arange(S)[None,:]*np.array([1,m])[:,None]/S
    P=-1j*np.sqrt(2./S)*np.exp(-1j*omega)
    z=(d[7]*P[None,None]).sum(-1)
    dyn=z*np.sqrt(d[2]*d[3])[:,None,:]
    dyn+=1j*(x*d[5])[:,None,:]*d[8].sum(-1)/np.sqrt(S)
    zeta=(d[9][...,0]+1j*d[9][...,1])*d[6][:,None,:]
    return np.sqrt(tau/dyn.shape[1])*np.cumsum(dyn,axis=1)+zeta

def modes(y):
    u=np.stack([y.real,y.imag],axis=-1).reshape(y.shape[:2]+(4,))
    return dct(u,type=2,axis=1,norm='ortho',workers=1)[:,1:]

def mean_rate(x,m):
    n=len(x)
    t=np.stack([(1j*x).real,(1j*x).imag],-1).reshape(n,4)
    t[:,2:]*=m
    E=t[:,:,None]*t[:,None,:]*((.5**2+.5*1.75+1.75**2)/3.)
    E[:,:2,2:]*=.5;E[:,2:,:2]*=.5
    E+=np.eye(4)*.465*.1375
    return E

def known_rate(x,d):
    n=len(x)
    t=1j*x*d[5]
    a=np.stack([t.real,t.imag],-1).reshape(n,4)
    E=a[:,:,None]*a[:,None,:]
    shared=np.all(d[8][:,:,0]==d[8][:,:,1],axis=(1,2))
    E[~shared,:2,2:]=0.;E[~shared,2:,:2]=0.
    E+=np.repeat(d[2]*d[3],2,axis=1)[:,:,None]*np.eye(4)
    return E

def coeff(x,C,sig,m,lam,K):
    r=1j*2**(-.5*(m+1))*np.column_stack([m*x[:,0].conj()**(m-1)*x[:,1],x[:,0]**m])
    R=np.stack([r.real,r.imag],-1).reshape(len(x),4)
    s=np.repeat(sig,2,axis=1)
    eig,U=np.linalg.eigh(C/(s[:,None,:]*s[:,:,None]))
    t=np.einsum('nij,ni->nj',U,R/s)
    j=np.arange(1,K)
    z=.5*np.pi*j/K
    alpha=1./(4.*K*K*np.sin(z)**2)
    w=(-2.*np.sqrt(2.)*alpha*np.cos(z)*(j%2))[None,:,None]*t[:,None,:]
    a=w/(1.+lam*alpha[None,:,None]*eig[:,None,:])
    target=(a*w).sum((1,2))
    return np.einsum('nij,nkj->nki',U,a)/s[:,None,:],target

def trial(m,K,lam,seed):
    n=64
    tau=lam/K
    b=np.sqrt(K)*tau
    d=draws(n,K,m,seed)
    t=np.random.default_rng(seed+400000).uniform(-.8,.8,n)
    Y,A=labels(d,m,t,tau,details=True)
    z=modes(Y)
    x=(d[0]-1j*d[1])/np.sqrt(2.)
    v=Y.mean(1)
    f,I=coeff(x,known_rate(x,d),d[6],m,lam,K)
    g,_=coeff(v,known_rate(v,d),d[6],m,lam,K)
    sig=np.sqrt(np.clip((abs(np.diff(Y,axis=1))**2).mean(1)/4.,.018**2,.16**2))
    h,_=coeff(v,mean_rate(v,m),sig,m,lam,K)
    oracle=(f*modes(frozen_obs(d,m,tau))).sum((1,2))
    known=(g*z).sum((1,2))
    marginal=(h*z).sum((1,2))
    L=A[:,0]/b
    linear=A[:,6]/b
    def sq(q):return float(np.mean(q*q))
    return dict(m=m,K=K,c=lam,seed=seed,n=n,level=float(I.mean()),linear=sq(linear),
           true=sq(L),oracle=sq(oracle),boundary=sq(linear-oracle),microscopic=sq(L-linear),
           proxy=sq(known-oracle),actual=sq(L-known),marginal=sq(L-marginal),
           lower_known=float(np.mean(2*L*known-known**2)),
           lower_marginal=float(np.mean(2*L*marginal-marginal**2)),
           div=sq(A[:,1]/b),slope=float(np.mean(L*oracle)))

if __name__=='__main__':
    rows=[]
    for m in [3]:
        for ix,c in enumerate([1.e-5,.001,.1]):
            for i,K in enumerate([12,48,192,768]):
                block=[trial(m,K,c,1884000000+10000*ix+100*i+b)for b in range(24)]
                rows.extend(block)
                save('counterexample_origin_nonlinear',rows)
                level=np.mean([x['level']for x in block])
                print(K,c,level,{k:round(np.mean([q[k]for q in block])/level,6)
                      for k in ['true','oracle','boundary','microscopic','proxy','actual','marginal']},flush=True)
