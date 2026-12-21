"""Check the working control against an independent dense real-coordinate tangent."""
from common import *
from period_core import S,draws,quadrature,TAU
from period_shift import mask,clock_stats
from period_bounded import simulate
import counterexample_window as win
def sat(x):
    u=abs(x)-4.
    if u<=0.:return x,1.
    return np.sign(x)*(4.+u/(1.+u**4)**.25), (1.+u**4)**(-1.25)
def dense(data,m,tau,i,x,shared):
    K=len(x);h=tau/(K*S)
    nclock=1 if shared else 2
    noise=K*S*(2+nclock)+4*K
    width=noise+1
    B=quadrature(m)
    D=data[2][i]*data[3][i]
    v=data[5][i];s=data[6][i]
    st=np.zeros((2,2,width))
    read=np.zeros((K,2,2,width))
    omega=np.array([1,m])*2.*np.pi/S
    cs=np.cos(omega);sn=np.sin(omega)
    for k in range(K):
        q=np.sqrt(2.)*x[k].real
        p=-np.sqrt(2.)*x[k].imag
        for j in range(S):
            step=k*S+j
            read[k]+=B[:,:,j,None]*st[:,0,None,:]
            qx,dq=sat(q[0]);qy,dr=sat(q[1])
            f=np.array([m*qx**(m-1)*dq*qy,qx**m*dr])
            st[:,1,-1]-=h*(.5 if step==0 else 1.)*f
            st[0,1,2*step]=2.*np.sqrt(h*D[0])+st[0,1,2*step]
            st[1,1,2*step+1]=2.*np.sqrt(h*D[1])+st[1,1,2*step+1]
            a=st[:,0]*cs[:,None]+st[:,1]*sn[:,None]
            b=st[:,1]*cs[:,None]-st[:,0]*sn[:,None]
            st[:,0]=a;st[:,1]=b
            q,p=cs*q+sn*p,cs*p-sn*q
            for l in range(2):
                col=2*K*S+step*nclock+l% nclock
                st[l,0,col]+=np.sqrt(h)*v[l]*p[l]
                st[l,1,col]-=np.sqrt(h)*v[l]*q[l]
        for l in range(2):
            for z in range(2):
                read[k,l,z,K*S*(2+nclock)+4*k+2*l+z]=s[l]
    y=read.reshape(4*K,width)
    J=y[:,:-1];r=y[:,-1]
    z=J.T@np.linalg.solve(J@J.T,r)
    c=z[2*K*S:K*S*(2+nclock)].reshape(K,S,nclock)
    c=np.broadcast_to(c,(K,S,2)).transpose(0,2,1)
    s=read.reshape(K,4,width).copy()
    s[1:]-=s[:-1].copy()
    mat=s.reshape(4*K,width)
    return c,mat[:,:-1]@mat[:,:-1].T,mat[:,-1]
def run():
    rows=[]
    for m in [1,2,3]:
        for K in [1,3,12,33]:
            for shared in [True,False]:
                for stress in [0,1]:
                    seed=1850000000+100000*m+100*K+10*stress+int(shared)
                    d=draws(1,K,m,seed,clock='shared' if shared else 'independent')
                    if stress:
                        d[0][:]=[4.72,-4.87];d[1][:]=[-.4,1.]
                    tau=.12 if stress else TAU
                    y=simulate(d,m,.27,tau)[0]
                    diag,lower,p,A,M,sh=win.system(d,m,y,tau)
                    v=win.direction(d,m,y,tau,check=True)[0]
                    z=win.states(d,y,tau)[0]
                    r,Q,target=dense(d,m,tau,0,z,shared)
                    D=np.zeros((K,4,K,4))
                    for j in range(K):
                        D[j,:,j,:]=diag[0,j]
                        if j:
                            D[j,:,j-1,:]=lower[0,j-1]
                            D[j-1,:,j,:]=lower[0,j-1].T
                    err=dict(v=float(abs(v-r).max()),p=float(abs(p.ravel()-target).max()),
                             covariance=float(abs(Q-D.reshape(4*K,4*K)).max()))
                    assert max(err.values())<1.e-9,(m,K,tau,err)
                    rows.append(dict(m=m,K=K,shared=int(shared),stress=stress,**err))
    save('counterexample_window_check',rows)
    print(len(rows),{k:max(row[k] for row in rows) for k in err})
if __name__=='__main__':run()
