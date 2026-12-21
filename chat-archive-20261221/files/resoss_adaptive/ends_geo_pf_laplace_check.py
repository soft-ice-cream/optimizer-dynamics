"""Independent derivatives and analytic marginalization tests."""
from common import np,save
from period_core import draws,quadrature,S
import ends_geo_pf_laplace as lap
import ends_geo_pf_smooth as sm

def derivative(m,clock,seed,K=12,c=8.64):
    d=draws(1,K,m,seed,c/K,clock)
    y,M,truth,_=sm.anchor(d,m,c/K,np.random.default_rng(seed+1),'prior')
    p=lap.model.chart(y,m,c/K)
    h=truth['slots'][0].copy()
    z=truth['x'][0]
    x=np.empty(4);x[::2]=abs(z);x[1::2]=np.angle(z)
    sign=truth['s'][0];coef=quadrature(m)
    xi=d[7][0,0].copy();clk=d[8][0,0].copy()
    phase=p['phase'][0,0];ph1=p['phase'][0,1];rho=p['r'][0,0]
    args=(m,c/K/K,phase,ph1,rho,sign,True,coef)
    Y=np.empty(8);J=np.empty((8,5));B=np.empty((8,2,2,S))
    lap._block(x,h,*args,xi,clk,0.,0.,0.,Y,J,B)
    def ref():
        u=np.empty(8)
        lap._exact(x,h,xi,clk,*args,u[:4],u[4:])
        return u
    e0=np.max(abs(ref()-Y));e1=e2=e3=0.
    delta=1.e-5
    for j in range(5):
        w=x if j<4 else h
        v=w[j]
        w[j]=v+delta;a=ref()
        w[j]=v-delta;b=ref()
        w[j]=v
        e1=max(e1,np.max(abs((a-b)/(2.*delta)-J[:,j])))
    for u in range(2):
        for l in range(2):
            if u==1 and l==1 and h[6]>.5:continue
            for k in range(S):
                w=xi if u==0 else clk
                v=w[l,k]
                idx=slice(None)if u==1 and h[6]>.5 else l
                w[idx,k]=v+delta;a=ref()
                w[idx,k]=v-delta;b=ref()
                w[idx,k]=v
                e2=max(e2,np.max(abs((a-b)/(2.*delta)-B[:,u,l,k])))
    # Forward 12-column Jacobian from the separate smoother.
    state=sm.chart.prepare(y,m,c/K)
    L=np.zeros((8,8));R=np.empty((2,2,S,8))
    sm.tangent._basis(0,0,h,state['G'][0],state['U'],L,R)
    T=np.zeros((2,2,S,12));T[:,:,:,4:]=R
    F=np.empty(8);A=np.empty((8,12))
    sm._linear(x,h,xi,clk,*args,T,F,A)
    e3=max(np.max(abs(J[:,:4]-A[:,:4])),np.max(abs(B.reshape(8,-1)@R.reshape(-1,8)-A[:,4:])))
    assert max(e0,e1,e2,e3)<1.e-7
    return dict(m=m,clock=clock,seed=seed,value=e0,state=e1,noise=e2,dual=e3)

def dense(seed,last):
    rng=np.random.default_rng(seed)
    h=np.ones(9);h[7:]=rng.uniform(.02,.15,2)
    rho=rng.uniform(.5,1.4,2)
    y=rng.normal(size=4);x=rng.normal(size=4)
    Y=rng.normal(size=8);xi=rng.normal(size=(2,S));clk=rng.normal(size=(2,S))
    B=rng.normal(size=(8,2,2,S))*.01
    J=rng.normal(size=(8,5))*.08;J[:4,:4]+=np.eye(4);J[4:,:4]+=np.eye(4)
    delta=rng.uniform(-1.,1.)
    m1=rng.normal(size=4);k1=rng.normal(size=4)*.1
    U=rng.normal(size=(4,4));V1=np.linalg.cholesky(.01*(np.eye(4)+U@U.T))
    mu=np.empty(4);V=np.zeros((4,4));kappa=np.empty(4);grad=np.empty((8,6))
    z0,z1,z2=lap._message(Y,J,B,x,xi,clk,delta,y,h,rho,m1,V1,k1,last,mu,V,kappa,grad)
    n=4 if last else 8
    C=np.zeros((8,8));C[:4,:4]=np.diag(np.repeat(h[7:]**2,2))
    C[1,1]/=rho[0]**2;C[3,3]/=rho[1]**2;C[4:,4:]=V1@V1.T
    H=B.reshape(8,-1)
    G=C[:n,:n]+H[:n]@H[:n].T
    P=np.linalg.inv(G)
    d=np.r_[y,m1]-Y+J@np.r_[x,delta]+H@np.r_[xi.ravel(),clk.ravel()]
    A=J[:n,:4]
    b=(J[:,4]-np.r_[np.zeros(4),k1])[:n]
    cov=np.linalg.inv(A.T@P@A)
    err=np.max(abs(cov-V@V.T));g=0.
    for t in (-1.1,-.03,.85):
        e=d[:n]-t*b
        center=cov@A.T@P@e
        v=e-A@center
        ref=.5*(np.linalg.slogdet(cov)[1]-np.linalg.slogdet(G)[1]-v@P@v)
        err=max(err,np.max(abs(center-mu-kappa*t)),abs(z0+z1*t-.5*z2*t*t-ref))
        g=max(g,np.max(abs(P@v-grad[:n]@np.r_[1.,-center,-t])))
    assert max(err,g)<1.e-8
    return dict(seed=seed,last=int(last),error=err,gradient=g)

def check():
    a=[derivative(m,c,3008620000+m*100+10*j+2*k)for m in (1,2,3)
       for j,c in enumerate(('independent','shared'))for k in range(4)]
    b=[dense(3008621000+i,i%2==0)for i in range(64)]
    save('ends_geo_pf_laplace_derivative',a)
    save('ends_geo_pf_laplace_dense',b)
    print({k:max(t[k]for t in a)for k in ('value','state','noise','dual')},
          {k:max(t[k]for t in b)for k in ('error','gradient')})
if __name__=='__main__':check()
