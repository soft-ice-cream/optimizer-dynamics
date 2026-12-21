"""Full-matrix check of tangent force and frozen-Jacobian CG corrections."""
from common import np,save
from scipy.linalg import block_diag
from scipy.sparse.linalg import cg
import period_core as pc
import period_shift as ps
import period_flow_kernel as pf
import period_flow_kernel_check as dense
import period_flow_fast as fast

def reference(d,m,t,tau,q,steps):
    K=d[7].shape[0];N=K*pc.S;P=N+2*K
    h=tau/N
    matrices=[dense.matrix(d,m,tau,l,d[8]) for l in (0,1)]
    A=block_diag(*(a[0] for a in matrices))
    Q=block_diag(*(np.column_stack((a[2],np.zeros((N,2*K)))) for a in matrices))
    X=np.concatenate([a[3] for a in matrices])
    Pi=np.eye(2*P)-A.T@np.linalg.solve(A@A.T,A)
    xi=np.concatenate([np.r_[d[7][:,l].ravel(),d[9][:,l].ravel()] for l in (0,1)])
    w=-h*np.exp(-2*d[3]*h)/np.sqrt(-d[2]*np.expm1(-4*d[3]*h))
    step=np.ones(N);step[0]=.5
    def force(a):
        x,y=a[:N],a[N:]
        return np.r_[w[0]*step*m*x**(m-1)*y,np.zeros(2*K),w[1]*step*x**m,np.zeros(2*K)]
    def jac(a):
        z=np.zeros((2*P,2*N))
        for l in (0,1):
            v=a.astype(complex)
            v[l*N:(l+1)*N]+=1j*1.e-20
            gradient=force(v).imag/1.e-20
            for j in (0,1):
                z[j*P:j*P+N,l*N:(l+1)*N]=np.diag(gradient[j*P:j*P+N])
        return z@Q
    D=force(q);J=jac(q)
    U=xi+t*D
    assert np.max(abs(q-X-Q@U))<1.e-10
    mu=X+Q@(U-Pi@U)
    C=Q@Pi
    sig=np.sqrt(np.maximum(0.,np.einsum('ij,ij->i',C,Q)))
    a,b=np.polynomial.hermite_e.hermegauss(4)
    b/=np.sqrt(2*np.pi)
    r=np.zeros(2*P);G=np.zeros_like(J)
    for node,weight in zip(a,b):
        # Second-mode dependence is affine, and posterior modes independent.
        x=mu.copy();x[:N]+=node*sig[:N]
        r+=weight*force(x);G+=weight*jac(x)
    W=Pi@D
    tr=np.trace(Pi@J)
    raw=xi@D
    heat=raw-xi@(W-t*(J@W))+tr
    # Deliberately omit the sensor terms to quantify this trap.
    thermal_only=xi.copy()
    for l in (0,1):thermal_only[l*P+N:(l+1)*P]=0.
    missing=(xi-thermal_only)@W
    B=np.eye(2*P)-t*G
    mtx=Pi@B.T@B@Pi+np.eye(2*P)-Pi
    rhs=Pi@B.T@r
    start=Pi@r
    dlist=[]
    def keep(x):dlist.append(x.copy())
    res,_=cg(mtx,rhs,x0=start,maxiter=steps,rtol=1.e-13,atol=1.e-13,callback=keep)
    while len(dlist)<steps:dlist.append(res)
    corrections=[]
    for z in dlist:
        diff=z-start
        if np.max(abs(A@diff))>1.e-7:raise ArithmeticError('CG tangent violated observation')
        corrections.append(-xi@(diff-t*(J@diff)))
    return raw,heat,np.array(corrections),missing

def check():
    rows=[]
    for m in (1,2,3):
        for j,(K,tau,clock) in enumerate(((1,.72,'shared'),(3,.51,'independent'),(12,.72,'mix'))):
            seed=1455500000+m*10000+j*100
            d=pc.draws(4,K,m,seed,tau,clock)
            d[6][0]=.018;d[6][1]=.16
            t=np.array([-.8,.5,0.,.8])
            y=pc.physical(d,m,tau,theta=t)[0]
            v=ps.direction(ps.smooth(d,y,tau),d,m,tau)
            f=pf.fields(d,m,t,v,tau)
            raw,heat,kappa,delta=fast.components(d,m,t,f,v,tau,steps=4)
            yr,out=fast.labels(d,m,t,tau,steps=4)
            assert np.max(abs(out['cg4_clock']-kappa-heat-delta[:,3]))<1.e-8
            assert np.max(abs(y-yr))<1.e-9
            for i in range(len(t)):
                q=f.q[i].transpose(1,0,2).reshape(-1)
                a,b,u,miss=reference(tuple(x[i] for x in d),m,t[i],tau,q,4)
                e=abs(u-delta[i])
                row=dict(m=m,K=K,seed=seed,tau=tau,clock=clock,theta=t[i],idx=i,
                        raw=abs(raw[i]-a),force=abs(heat[i]-b),delta_error=e.max(),
                        delta=delta[i,-1],sensor_term=miss)
                if max(row['raw'],row['force'],row['delta_error'])>1.e-7:raise ArithmeticError(row)
                rows.append(row)
            print('checked',m,K,flush=True)
    save('period_global_flow_fast_check',rows)
    print({j:max(abs(r[j])for r in rows)for j in ('raw','force','delta_error','sensor_term')})
if __name__=='__main__':check()
