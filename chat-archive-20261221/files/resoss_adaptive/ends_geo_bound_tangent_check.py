"""Dense, finite-difference check of the visible-coordinate proposal."""
from common import np,save
from scipy.linalg import block_diag
from period_core import draws,quadrature,S
from ends_geo_dev import DESIGN
from ends_geo_bound_flow_check import kernel,period
import ends_geo_bound as bound
import ends_geo_bound_chart as chart
import ends_geo_bound_flow as flow
import ends_geo_bound_dual as dual
import ends_geo_bound_tangent as tangent

def trial(i,shared):
    m,K,c=DESIGN[i];tau=c/K;eps=tau/K
    seed=3007800000+10*i+int(shared)
    d=draws(1,K,m,seed,clock='shared'if shared else'independent')
    rng=np.random.default_rng(seed+1000)
    b=bound.feedback.bundle(d,m,tau,rng,details=True,cap=1.)
    y=bound.feedback.draw(b)[0]
    h=chart.static(d)[0]
    s=chart.prepare(y,m,tau)
    p=s['p'];phase=p['phase'][0];rho=p['r'][0];obs=p['obs'][0]
    owner=np.array([0])
    sign=b['s'][0]
    x=b['xp'if sign>0 else'xn']
    sol=dual._endpoint(s,owner,h[None],b['s'],rng,x=x,xi=d[7],clk=d[8],truncate=False,recenter=(1,1.))
    goal=sol['logA'][0]+sol['logZ'][0]
    arrays=flow._backends(owner,h[None],p['obs'],p['r'],*s['G'],eps,b['s'])
    mean,scale,mu,V=(u[0]for u in arrays[1:5])
    coord=np.empty(4)
    coord[::2]=abs(x[0]);coord[1::2]=phase[0]+np.angle(x[0]*np.exp(-1j*phase[0]))
    t=np.linalg.solve(V[0],coord-mu[0])
    val=.5*t@t+np.linalg.slogdet(V[0])[1]+np.log(abs(x[0])).sum()
    nb=1 if shared else 2
    error=orth=jac=0.
    for k in range(K):
        last=k+1==K;kk=k if last else k+1
        A=kernel(s,h,k)
        F=np.vstack([A[:4],A[4:]-A[:4]])
        L=np.linalg.cholesky(F@F.T)
        U=np.linalg.solve(L,F).T
        orth=max(orth,np.max(abs(U.T@U-np.eye(8))))
        T=A[:4]if last else A
        R=np.diag(scale[k]**2)
        z=obs[k]-coord-mean[k,0]
        if not last:
            z=np.r_[z,mu[k+1]-coord-mean[k,0]-mean[k,1]]
            R=block_diag(R,V[k+1]@V[k+1].T)
        eta=np.r_[d[7][0,k].ravel(),d[8][0,k,:nb].ravel()]
        u=U.T@eta
        center=U.T@T.T@np.linalg.solve(T@T.T+R,z)
        def unpack(t):
            v=eta+U@(t-u)
            heat=v[:2*S].reshape(2,S);clk=v[2*S:].reshape(nb,S)
            if nb==1:clk=np.repeat(clk,2,axis=0)
            return heat,clk
        def run(t):
            a,b=period(coord,h,*unpack(t),m,eps,phase[k],phase[kk],rho[k],sign,k==0)
            return np.r_[a,b]
        step=np.eye(8)*1.e-5
        J=np.array([(run(center+j)-run(center-j))/2.e-5 for j in step]).T
        w=run(center)
        J0=np.empty((8,8));w0=np.empty(8)
        basis=np.empty((2,2,S,8))
        tangent._basis(0,k,h,s['G'][0],s['U'],np.zeros((8,8)),basis)
        tangent._tangent(coord,h,*unpack(center),m,eps,phase[k],phase[kk],rho[k],sign,
                          k==0,quadrature(m),basis,w0,J0)
        error=max(error,np.max(abs(w-w0)));jac=max(jac,np.max(abs(J-J0)))
        obsnow=obs[k]if last else np.r_[obs[k],mu[k+1]]
        J=J[:len(z)]
        a=obsnow-w[:len(z)]+J@center
        b=a-J@u
        D=R+J@J.T
        val+=.5*(np.linalg.slogdet(R)[1]-np.linalg.slogdet(D)[1]
                      -a@np.linalg.solve(D,a)+b@np.linalg.solve(R,b))
        val-=np.log(scale[k]).sum()
        coord=run(u)[4:]
    if max(abs(val-goal),error,jac,orth)>2.e-6:
        raise ArithmeticError((i,shared,val,goal,error,jac,orth))
    return dict(i=i,m=m,K=K,c=c,seed=seed,shared=int(shared),orth=orth,path=error,
                tangent=jac,log_ratio=abs(val-goal))
def run():
    rows=[trial(i,b)for i in range(len(DESIGN))for b in (True,False)]
    save('ends_geo_bound_tangent_check',rows)
    print(*[f"{k} {max(z[k]for z in rows):.3g}"for k in list(rows[0])[6:]])
if __name__=='__main__':run()
