"""Independent dense complex-step reference for score-gradient controls."""
from common import np,save
from scipy.linalg import block_diag
import period_flow_kernel_check as dense
import period_flow_kernel as pf
import period_core as pc
import period_shift as ps
import period_flow_fast as fast
import period_flow_fast_opt as opt

def reference(d,m,t,v,tau,y,centers):
    K=d[7].shape[0];N=K*pc.S;P=N+2*K
    h=tau/N;eps=1.e-22
    matrices=[dense.matrix(d,m,tau,l,d[8]+1j*eps*v) for l in (0,1)]
    a=block_diag(*(r[0] for r in matrices))
    q=block_diag(*(np.column_stack((r[2],np.zeros((N,2*K)))) for r in matrices))
    o=np.concatenate([r[1] for r in matrices]);x=np.concatenate([r[3] for r in matrices])
    A,Q,O,X=[np.ascontiguousarray(z.real) for z in (a,q,o,x)]
    Da,Dq,Do,Dx=[np.ascontiguousarray(z.imag/eps) for z in (a,q,o,x)]
    R=A@A.T
    Dg=Da@A.T+A@Da.T
    L=np.linalg.solve(R,A).T
    pi=np.eye(2*P)-L@A
    xi=np.concatenate([np.r_[d[7][:,l].ravel(),d[9][:,l].ravel()] for l in (0,1)])
    y=np.stack([y.T.real,y.T.imag],-1).ravel()
    mu=L@(y-O)
    mp=Da.T@np.linalg.solve(R,y-O)-L@(Do+Dg@np.linalg.solve(R,y-O))
    step=np.ones(N);step[0]=.5
    w=-h*np.exp(-2*d[3]*h)/np.sqrt(-d[2]*np.expm1(-4*d[3]*h))
    c1=np.diag(Q@pi)[:N]
    a=m*w[0]*step;b=w[1]*step
    def derv(z):
        x,y=z[:N],z[N:]
        dz=a*(m-1)*x**max(0,m-2)*y
        dy=a*x**(m-1)
        de=m*b*x**(m-1)
        d=np.r_[dy*y,np.zeros(2*K),b*x**m,np.zeros(2*K)]
        return d,dz,dy,de
    def times(dx,dy,de,r):
        return np.r_[dx*r[:N]+dy*r[N:],np.zeros(2*K),de*r[:N],np.zeros(2*K)]
    def jac(z):
        _,dx,dy,de=derv(z)
        mat=np.zeros((2*P,2*N))
        mat[:N,:N]=np.diag(dx);mat[:N,N:]=np.diag(dy)
        mat[P:P+N,:N]=np.diag(de)
        return mat@Q
    def value(u):
        r=X+Q@u
        d,dx,dy,de=derv(r)
        e=u-t*d
        W=pi@d
        h=e@(d-W+t*times(dx,dy,de,Q@W))+c1@dx
        du=mp-L@(Da@(u-mu))
        dq=Dx+Dq@u+Q@du
        clock=h-t*(du@d+e@times(dx,dy,de,dq))
        return np.array([h,clock])
    _,u=dense.actual(d,m,tau,t)
    actual=np.concatenate([np.r_[u[:,l].ravel(),d[9][:,l].ravel()] for l in (0,1)])
    trueB=np.eye(2*P)-t*jac(X+Q@actual)
    ans=np.empty((centers+1,4))
    z=mu.copy()
    for j in range(centers+1):
        q=X+Q@z
        d0=derv(q)[0];B=np.eye(2*P)-t*jac(q)
        # Independent differentiation of the full score on the fibre.
        grad=np.array([value(z+1j*eps*r).imag/eps for r in pi])
        def scale(p):
            sq=p@p
            return (p*(sq/((B@p)@(B@p))) if sq>1.e-25 else p*0.),sq
        for l in range(2):
            v,sq=scale(grad[:,l])
            ans[j,l]=-xi@(trueB@v)
            ans[j,2+l]=sq
        z-=scale(pi@(B.T@(z-t*d0)))[0]
    return ans

def test():
    rows=[]
    for m in (1,2,3):
        for j,(K,tau,clock) in enumerate(((1,.72,'shared'),(3,.51,'independent'))):
            seed=1455800000+m*10000+j*100
            d=pc.draws(4,K,m,seed,tau,clock)
            d[6][0]=.018;d[6][1]=.16
            t=np.array([-.8,.5,0.,.8])
            y=pc.physical(d,m,tau,theta=t)[0]
            v=ps.direction(ps.smooth(d,y,tau),d,m,tau)
            f=pf.fields(d,m,t,v,tau)
            got=opt.correction(d,m,t,f,v,tau,centers=2)
            for i in range(len(t)):
                ref=reference(tuple(x[i] for x in d),m,t[i],v[i],tau,y[i],2)
                diff=abs(got[i]-ref)
                row=dict(m=m,K=K,tau=tau,clock=clock,seed=seed,idx=i,theta=t[i],
                         plain=diff[:,0].max(),shift=diff[:,1].max(),norm=diff[:,2:].max(),
                         relative=np.max(diff/(1.+abs(ref))))
                if row['relative']>1.e-7:raise ArithmeticError((row,got[i],ref))
                rows.append(row)
            print('checked',m,K,flush=True)
    save('period_global_flow_fast_opt_check',rows)
    print({k:max(r[k] for r in rows) for k in ('plain','shift','norm','relative')})
if __name__=='__main__':test()
