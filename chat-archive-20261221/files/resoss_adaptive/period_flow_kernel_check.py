"""Independent dense and finite-difference checks for period_flow_kernel.

No calls to the smoothing primitives in the reference computations.
"""
from common import np,time,save,record
import hashlib,sys,numba,platform
from pathlib import Path
import period_core as pc
import period_flow_kernel as fk

def actual(d,m,tau,theta):
    q,p,F,gamma,det,nu,sig,xi,c,err=d
    K=xi.shape[0];N=K*pc.S;h=tau/N
    g=np.exp(-2*gamma*h);b=np.sqrt(-F*np.expm1(-4*gamma*h))
    z=q+1j*p
    u=np.zeros_like(xi);a=np.zeros_like(xi)
    for k in range(K):
        for j in range(pc.S):
            ang=np.array([1,m])*2*np.pi/pc.S+h*det+np.sqrt(h)*nu*c[k,:,j]
            x=z.real.copy();a[k,:,j]=x
            f=np.array([m*x[0]**(m-1)*x[1],x[0]**m])
            half=.5 if j==0 and k==0 else 1.
            u[k,:,j]=xi[k,:,j]-g*theta*h*half*f/b
            z=(x+1j*(g*z.imag+b*u[k,:,j]))*np.exp(-1j*ang)
    return a,u

def matrix(d,m,tau,l,c):
    # Impulse response matrix of the affine empty map. Last column is offset.
    q,p,F,gamma,det,nu,sig=d[:7]
    K=c.shape[0];N=K*pc.S;h=tau/N
    n=1 if l==0 else m
    phase=2*np.pi*n/pc.S+h*det[l]+np.sqrt(h)*nu[l]*c[:,l].reshape(N)
    g=np.exp(-2*gamma[l]*h);b=np.sqrt(-F[l]*np.expm1(-4*gamma[l]*h))
    x=np.zeros(N+1,dtype=phase.dtype);v=x.copy()
    x[-1]=q[l];v[-1]=p[l]
    out=np.empty((N,N+1),dtype=x.dtype)
    for j,(a,r) in enumerate(zip(np.cos(phase),np.sin(phase))):
        out[j]=x
        v*=g;v[j]+=b
        x,v=a*x+r*v,a*v-r*x
    z=np.exp(-2j*np.pi*n*(np.arange(pc.S)//2)/pc.P)
    z[1::2]=0.
    C=np.vstack((z.real,z.imag))*np.sqrt(2.)/pc.P
    T=(C@out.reshape(K,pc.S,N+1)).reshape(2*K,N+1)
    A=np.column_stack((T[:,:N],np.eye(2*K)*sig[l]))
    return A,T[:,-1],out[:,:N],out[:,-1]

def perturbed(d,m,tau,l,c,y,residual):
    A,o,Q,x=matrix(d,m,tau,l,c)
    G=A@A.T
    h=np.linalg.solve(G,y-o)
    z=residual+A.T@np.linalg.solve(G,y-o-A@residual)
    logp=-.5*(np.linalg.slogdet(G)[1]+h@(y-o))
    return np.r_[logp,z,x+Q@z[:len(x)]]

def dense(d,m,tau,l,y,U,direction,a,b,fd):
    K=len(y)//2;N=K*pc.S
    eps=1.e-22
    vals=matrix(d,m,tau,l,d[8]+1j*eps*direction)
    A,o,Q,x=[v.real.copy() for v in vals]
    D,t,R,s=[v.imag/eps for v in vals]
    del vals
    G=A@A.T
    r=y-o;h=np.linalg.solve(G,r)
    L=np.linalg.solve(G,A)
    mu=A.T@h
    dG=D@A.T+A@D.T
    dmu=D.T@h-L.T@(t+dG@h)
    residual=U-mu
    # Differentiate the projector as a full product, without assuming A z=0.
    proj=-D.T@(L@residual)+L.T@(dG@(L@residual)-D@residual)
    dz=dmu+proj
    dq=s+R@U[:N]+Q@dz[:N]
    ell=t@h+.5*(h@dG@h-np.trace(np.linalg.solve(G,dG)))
    qh=x+Q@mu[:N]
    C=Q@A[:,:N].T
    V=np.sum(Q*Q,axis=1)-np.einsum('ij,ji->i',Q@L[:,:N].T,C.T)
    cov=np.diag(Q)-np.einsum('ij,ji->i',C,L[:,:N])
    def weight(z):return np.r_[Q.T@z[:,0]+z[:,1],np.zeros(2*K)]
    wa=weight(a);wb=weight(b)
    v=wa-L.T@(A@wa)
    var=v@wa;both=v@wb
    check=0.
    if fd:
        step=2.e-4
        def f(t):return perturbed(d,m,tau,l,d[8]+t*direction,y,residual)
        got=(f(-2*step)-8*f(-step)+8*f(step)-f(2*step))/(12*step)
        check=np.max(abs(got-np.r_[ell,dz,dq]))
    return dict(qhat=qh,uhat=mu[:N],etahat=mu[N:],qdot=dq,udot=dz[:N],etadot=dz[N:],
                varq=V,covqu=cov),ell,var,both,np.max(abs(proj)),check,np.max(abs(A@U+o-y))

def check():
    rows=[]
    for m in (1,2,3):
        for j,(K,tau,clock) in enumerate(((1,.72,'shared'),(3,.51,'independent'),
                                           (12,.72,'mix'),(24,.72,'shared'),(48,.72,'independent'))):
            seed=1454200000+m*10000+j*100
            rng=np.random.default_rng(seed+31)
            n=3 if K<=12 else 1
            data=pc.draws(n,K,m,seed,tau,clock)
            data[6][0]=.018
            if n>1:data[6][1]=.16
            theta=np.array([.43,-.28,0.])[:n]
            y=pc.physical(data,m,tau,theta=theta)[0]
            v=rng.standard_normal(data[8].shape)
            mask=(data[8][:,:,0]==data[8][:,:,1]).all((1,2))
            v[mask,:,1]=v[mask,:,0]
            z=fk.fields(data,m,theta,v,tau)
            C=pc.quadrature(m)
            dy=np.einsum('nklj,ltj->nklt',z.qdot,C)+z.etadot*data[6][:,None,:,None]
            a,b=rng.standard_normal((2,)+v.shape+(2,))
            var=fk.covariance(z,(a[...,0],a[...,1]))
            cross=fk.covariance(z,a,b)
            sym=fk.covariance(z,b,a)
            for i in range(n):
                d=tuple(w[i] for w in data)
                x,u=actual(d,m,tau,theta[i])
                row=dict(m=m,K=K,seed=seed,idx=i,clock=clock,tau=tau,theta=theta[i],
                         y=np.max(abs(y[i]-z.y[i])),q=np.max(abs(x-z.q[i])),u=np.max(abs(u-z.u[i])),
                         eta=np.max(abs(d[9]-z.eta[i])),constraint=np.max(abs(dy[i])),
                         symmetry=abs(cross[i]-sym[i]))
                ell=ve=ce=diff=dis=imp=0.
                for l in range(2):
                    U=np.r_[u[:,l].ravel(),d[9][:,l].ravel()]
                    yy=np.stack((y[i,:,l].real,y[i,:,l].imag),1).ravel()
                    calc,dl,w,c,t,f,e=dense(d,m,tau,l,yy,U,v[i],
                                            a[i,:,l].reshape(-1,2),b[i,:,l].reshape(-1,2),K<=12)
                    ell+=dl;ve+=w;ce+=c
                    diff=max(diff,f);dis=max(dis,e);imp=max(imp,t)
                    for name,arr in calc.items():
                        err=np.max(abs(getattr(z,name)[i,:,l].ravel()-arr))
                        row[name]=max(err,row.get(name,0.))
                row.update(ell=abs(ell-z.ell[i]),variance=abs(ve-var[i]),covariance=abs(ce-cross[i]),
                           replay=dis)
                if max(list(row.values())[7:])>1.e-7:raise ArithmeticError(row)
                if diff>5.e-6:raise ArithmeticError((seed,i,diff))
                row['fd']=diff if K<=12 else ''
                row['projection_size']=imp
                rows.append(row)
            if K==3:
                zero=fk.fields(data,m,theta,None,tau)
                assert all(np.max(abs(w))==0. for w in [zero.ell,zero.qdot,zero.udot,zero.etadot])
                assert np.max(abs(zero.qhat-z.qhat))<1.e-11
            print('checked',m,K,flush=True)
    save('period_global_flow_check',rows)
    print({k:max(r[k] for r in rows if r[k]!='') for k in list(rows[0])[7:]},flush=True)

def bench():
    timings=[]
    for K in (12,48):
        for m in (1,2,3):
            for j in range(7):
                n=128
                seed=1454300000+m*10000+K*100+j
                d=pc.draws(n,K,m,seed)
                rng=np.random.default_rng(seed+50)
                t=rng.uniform(-.3,.3,n)
                v=rng.standard_normal(d[8].shape)
                mask=(d[8][:,:,0]==d[8][:,:,1]).all((1,2))
                v[mask,:,1]=v[mask,:,0]
                a=(d[7],d[8]);b=(v,d[7])
                start=time.perf_counter()
                z=fk.fields(d,m,t,v)
                e=time.perf_counter()
                x=fk.covariance(z,a)
                f=time.perf_counter()
                y=fk.covariance(z,a,b)
                g=time.perf_counter()
                assert np.isfinite(x+y).all() and np.min(x)>0.
                timings.append(dict(m=m,K=K,n=n,seed=seed,fields_ms=1000*(e-start)/n,
                              var_ms=1000*(f-e)/n,cov_ms=1000*(g-f)/n))
                del z
    save('period_global_flow_cost',timings)
    record('period_global_flow_meta',dict(python=sys.version,numpy=np.__version__,
          numba=numba.__version__,platform=platform.platform(),threads=numba.get_num_threads(),
          kernel=hashlib.sha256(Path(fk.__file__).read_bytes()).hexdigest()))
if __name__=='__main__':
    numba.set_num_threads(1)
    check()
    bench()
