"""Independent all-pairs Gaussian raw-moment oracle. Deliberately quadratic or worse."""
from common import np,save,record
import period_core as pc
import period_global as pg
import period_global_second as ps
import period_global_check as first

def posterior(d,m,y,l,tau):
    q0,p0,F,gamma,det,nu,sigma,_,clock,_=d
    K=len(y);S=pc.S;N=K*S;h=tau/N
    freq=(1,m)[l]
    g=np.exp(-2*gamma[l]*h)
    b=np.sqrt(F[l]*(-np.expm1(-4*gamma[l]*h)))
    a=2*np.pi*freq/S+h*det[l]+np.sqrt(h)*nu[l]*clock[:,l,:].ravel()
    q=np.zeros(N+1);q[0]=q0[l]
    p=np.zeros(N+1);p[0]=p0[l]
    G=np.empty((N,N+1))
    for j,(c,s) in enumerate(zip(np.cos(a),np.sin(a))):
        G[j]=q
        p*=g;p[j+1]=b
        q,p=c*q+s*p,c*p-s*q
    phase=np.exp(-2j*np.pi*freq*np.arange(S//2)/(S//2))
    V=(np.sqrt(2.)/(S//2))*(phase@G.reshape(K,S,N+1)[:,::2])
    H=np.stack((V.real,V.imag),1).reshape(2*K,N+1)
    z=np.stack((y[:,l].real,y[:,l].imag),1).ravel()
    R=H[:,1:]
    L=np.linalg.cholesky(R@R.T+sigma[l]**2*np.eye(2*K))
    white=np.linalg.solve(L,R)
    q0=G[:,0];Q=G[:,1:]
    xi=white.T@np.linalg.solve(L,z-H[:,0])
    # Full posterior covariance of all pre-kick q, eta. No Kalman factorization.
    C=np.eye(N)-white.T@white
    QC=Q@C
    q=q0+Q@xi
    return (q,xi),((QC@Q.T,QC),(QC.T,C)),-h*g/b

def table(means,covs,ids):
    # Raw Gaussian moment E[X_1 ... X_s]=mu_1 E[X_2 ...]+sum Cov(1,t) E[remaining].
    # The four formal variables are q_i,eta_i,q_j,eta_j for every pair (i,j).
    def mu(a):return means[a%2][ids,None] if a<2 else means[a%2][None,:]
    def cov(a,b):
        A=covs[a%2][b%2]
        if a<2:
            return A.diagonal()[ids,None] if b<2 else A[ids,:]
        return A.diagonal()[None,:] if b>=2 else A[:,ids].T
    memo={():1.}
    def M(key):
        if key not in memo:
            a=key[0];others=key[1:]
            out=mu(a)*M(others)
            for j,b in enumerate(others):
                out=out+cov(a,b)*M(others[:j]+others[j+1:])
            memo[key]=out
        return memo[key]
    return M

def dense(d,m,y,tau):
    means,covs,w=posterior(d,m,y,0,tau)
    qz,Cz,r=posterior(d,m,y,1,tau)
    N=len(qz[0])
    multiplier=np.ones(N);multiplier[0]=.5
    f=m*w;g=r
    V=0.;W=0.;L=0.
    for i in range(0,N,32):
        ids=slice(i,min(i+32,N))
        A=table(means,covs,ids);B=table(qz,Cz,ids)
        u=(0,)*(m-1)+(1,)
        v=(0,)*m
        a=(2,)*(m-1)+(3,)
        b=(2,)*m
        D=f*f*A((0,)*(2*m-2))*B((0,0))+g*g*A((0,)*(2*m))
        # The two mixed columns have identical total sums after transposition.
        Z=f*f*A(u+a)*B((0,2))+2*f*g*A(u+b)*B((0,3))+g*g*A(v+b)*B((1,3))
        H=f*A(u)*B((0,))+g*A(v)*B((1,))
        V+=multiplier[ids]@H[:,0]
        W+=multiplier[ids]@Z@multiplier
        L+=(multiplier[ids]**2)@D[:,0]
    return np.array((V,W-L))

def regression():
    rows=[]
    for m in (1,2,3):
        for j,(K,tau,clock) in enumerate(((1,.72,'shared'),(2,.43,'independent'),
                     (4,.72,'shared'),(12,.72,'mix'),(24,.31,'mix'),(48,.72,'independent'))):
            seed=1450300000+m*10000+j*100
            d=pc.draws(3,K,m,seed,tau,clock)
            d[6][0]=.018;d[6][1]=.16
            y=pc.physical(d,m,tau)[0]
            frozen=d[:7]+(None,d[8],None)
            a=ps.labels(d,m,tau)
            b=ps.from_observations(frozen,m,y,tau)
            c=pg.from_observations(frozen,m,y,tau)
            err=dict(m=m,K=K,tau=tau,clock=clock,seed=seed,mode=np.max(abs(a-b)),
                     first=np.max(abs(c-a[:,0])),dense_first=0.,dense_second=0.,relative=0.,
                     linear_first='',linear_second='')
            # Deliberately incompatible data to ensure supplied observations are used.
            y[1,-1,1]+=.03-.01j
            y[2,0,0]+=.02+.01j
            b=ps.from_observations(frozen,m,y,tau)
            for k in range(3 if K<=12 else 1):
                u=tuple(arr[k] for arr in d)
                expected=dense(u,m,y[k],tau)
                diff=abs(expected-b[k])
                err['dense_first']=max(diff[0],err['dense_first'])
                err['dense_second']=max(diff[1],err['dense_second'])
                err['relative']=max(float(np.max(diff/(1.+abs(expected)))),err['relative'])
            if m==1 and K in (1,4,12):
                u=tuple(arr[0] for arr in d)
                s=.001
                vals=np.array([first.linear_logp(u,y[0],i*s,tau) for i in (-2,-1,0,1,2)])
                v=np.expm1(vals-vals[2])
                l1=(v[0]-8*v[1]+8*v[3]-v[4])/(12*s)
                l2=(-v[0]+16*v[1]+16*v[3]-v[4])/(12*s*s)
                err['linear_first']=abs(l1-b[0,0]);err['linear_second']=abs(l2-b[0,1])
            print(err,flush=True)
            if max(err['mode'],err['first'],err['relative'])>1.e-7:raise ArithmeticError(err)
            if err['linear_first']!='' and max(err['linear_first'],err['linear_second'])>2.e-4:
                raise ArithmeticError(err)
            rows.append(err)
        save('period_global_second_check',rows)
    print('max', {k:max(float(r[k]) for r in rows if r[k]!='')
                  for k in ('mode','first','dense_first','dense_second','relative','linear_first','linear_second')})
if __name__=='__main__':regression()
