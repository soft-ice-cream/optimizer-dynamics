"""Independent posterior quadrature in physical time for ends_geo_wick."""
from common import np,save
from ends_geo_dev import pair
from ends_geo_wick import build,_radial,_angular,INNER,OUTER
from mixture_limit import V0,legendre
from functools import lru_cache

@lru_cache(None)
def hermite(k):
    x,w=np.polynomial.hermite.hermgauss(k)
    return np.sqrt(2.)*x,w/np.sqrt(np.pi)

def radial_quad(mu,sd,mean,score,var,cov,xr,xs,rate):
    lo=max(-12.,(INNER-mu)/sd);hi=min(12.,(OUTER-mu)/sd)
    if not lo<hi:raise ArithmeticError('Chosen diagnostic outside quadrature window.')
    w,p=legendre(64,lo,hi)
    p=p*(hi-lo)*np.exp(-.5*w*w)/np.sqrt(2.*np.pi)*(mu+sd*w)
    norm=p.sum()
    x,r=hermite(4)
    sig=np.sqrt(max(0.,var-(xr/sd)**2))
    state=mean+xr/sd*w[:,None]+sig*x
    slope=(cov-xr*xs/(sd*sd))/max(sig,1.e-13)
    adjoint=score+xs/sd*w[:,None]+slope*x
    return (state.reshape(-1),adjoint.reshape(-1),(p[:,None]*r/norm).reshape(-1),
            float(np.log(norm)))

def dense(data,t,shared,detvar):
    z,h,r,trend,w,link,base,corr,obs,phases,ref,phi,m,tau,fac,slot=data
    K=obs.shape[1];eps=tau/K
    r=np.clip(r[0],.2,1.7)
    state=slot[0,:,0]
    D,g,s=state[:,:3].T
    V=np.diag(D.repeat(2))
    v=r*np.array([1.,m])
    V[1::2,1::2]+=V0*(np.outer(v,v)if shared else np.diag(v*v))
    j=np.arange(K)
    time=eps*(np.minimum.outer(j,j)+.5-np.eye(K)/6.)
    T=eps*(np.tril(np.ones((K,K)))-.5*np.eye(K))
    d=np.zeros((K,4));d[:,3]=(j+.5)*eps*r[1]
    S=np.diag(np.tile(s.repeat(2),K))
    Q=S+np.kron(time,V)+detvar*np.outer(d,d)
    X=np.tile(np.eye(4),(K,1))
    Y=obs[0].copy()
    Y[:,::2]-=.5*corr[0]*s/r
    Y[:,1::2]*=r
    shift=t*ref[0].copy()
    shift[:,::2]+=-g*r+.5*D/r
    u=(Y-T@shift).reshape(-1)
    P=np.linalg.inv(Q)
    info=X.T@P@X
    W=np.linalg.inv(info)
    mu=W@X.T@P@u
    beta=u-X@mu
    ell=-.5*(np.linalg.slogdet(Q)[1]+np.linalg.slogdet(info)[1]+beta@P@beta)
    A=S@P
    e=A@beta
    E=S-A@S+A@X@W@X.T@A.T
    B=-A@X@W
    # Points at each k are (state, sensor adjoint) in the same tangent units.
    Tt=np.kron(T.T,np.eye(4))
    proj=Tt@np.diag(1./S.diagonal())
    Z=(Y.ravel()-e).reshape(K,4)
    L=(proj@e).reshape(K,4)
    C=-proj@E
    U=proj@B
    change=0.
    for k in range(K):
        a=4*k
        def channel(j):
            b=a+j
            return radial_quad(mu[j],np.sqrt(W[j,j]),Z[k,j],L[k,j],E[b,b],C[b,b],
                               -B[b,j],U[b,j],1.)
        x,l,p,logp=channel(0)
        y,h,q,logq=channel(2)
        if k==0:ell+=logp+logq
        v=np.zeros(4);v[1]=-m/r[0];v[3]=1./r[1]
        av=v@Z[k]
        sd=np.sqrt(v@E[a:a+4,a:a+4]@v)
        nodes,b=hermite(22)
        psi=av+sd*nodes
        # Integrate the angular conditional adjoint against unmodified sin/cos.
        M=L[k]+np.outer(nodes,C[a:a+4,a:a+4]@v/sd)
        sin=b@np.sin(psi)
        cos=(b*np.cos(psi))@M
        corr1=(3.-3.*x/r[0]+(x/r[0])**2)if m==1 else r[0]*x**(m-2)
        corr2=3.-3.*y/r[1]+(y/r[1])**2
        radial=-m*(p@(x**(m-1)*l))*(q@y)+(p@x**m)*(q@h)
        angular=m*(p@corr1)*(q@y)*cos[1]+(p@x**m)*(q@corr2)*cos[3]
        average=np.array([p@l,L[k,1],q@h,L[k,3]])
        change+=fac*(sin*radial+angular)-average@ref[0,k]
    # Integrating the unknown constant over the initial-coordinate Lebesgue
    # measure contributes K^{-2} relative to deleting four orthogonal modes.
    return ell+2.*np.log(K),t*change

def point(data,t,shared,detvar):
    z,h,r,trend,w,link,base,corr,obs,phase,ref,phi,m,tau,fac,slot=data
    K=obs.shape[1]
    R=np.empty((2,K,4));Q=np.empty((K,9))
    rho=np.clip(r[0],.2,1.7)
    ell=0.
    for l in range(2):
        ell+=_radial(r[0,l],l,m,t,rho[l],obs[0,:,2*l],z[0,:,l],h[0,:,l],
                trend,w,link,base[0,l],corr[0,l],slot[0,l,0],phi,tau,R[l])
    a,d=_angular(m,t,rho[0],rho[1],phase[0],ref[0],z[0],h[0],trend,w,V0,
            shared,slot[0,0,0],slot[0,1,0],phi,tau,fac,detvar,R[0],R[1],Q)
    return ell+a,d

def run():
    rows=[]
    for i in range(18):
        seed=3006200000+i
        y,r,m,K,c,tau,s=pair(i,seed,2)
        data=build(y[:1],m,tau,thermal=1,sensor=0,compress=False)
        for t in (-1.,1.):
            for shared in (0,1):
                for detvar in (0.,1.3**2/3.):
                    a,b=dense(data,t,shared,detvar);x,d=point(data,t,shared,detvar)
                    e0=abs(a-x);e1=abs(b-d)
                    if max(e0,e1)>1.e-7:raise ArithmeticError((i,t,shared,detvar,a,x,b,d,e0,e1))
                    rows.append(dict(i=i,m=m,K=K,c=c,seed=seed,sign=t,shared=shared,detvar=detvar,
                                     evidence=e0,response=e1,term=b))
    save('ends_geo_check_wick',rows)
    print(len(rows),*[max(z[k]for z in rows)for k in ('evidence','response')])
if __name__=='__main__':run()
