"""Independent integration-by-parts representation of the two-dimensional gate."""
from common import *
from duo_plan import AMP,DEV,dev_high,seed,K
from scipy.special import roots_legendre,softmax,eval_legendre
from functools import lru_cache
@lru_cache(3)
def grid(order,degree):
    x,w=roots_legendre(order)
    t=np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1).reshape(-1,2)
    logw=np.log(np.outer(w,w).ravel())
    P,dx,dy,W,UXX,UXY,UYX,UYY=fields(t,degree)
    return t,logw,P,np.stack([dx,dy],axis=-1),W,(UXX,UXY,UYX,UYY)
def fields(t,degree):
    a,b=np.array([(k-j,j)for k in range(1,degree+1)for j in range(k+1)]).T
    lam=a*(a+1.)+b*(b+1.)
    def leg(z,n):
        base=eval_legendre(n,z)
        d=n*(eval_legendre(np.maximum(n-1,0),z)-z*base)
        p=d/(1.-z*z)
        return base,d,p
    x,y=t[:,0:1],t[:,1:2]
    X,dX,X1=leg(x,a)
    Y,dY,Y1=leg(y,b)
    Q=X*Y
    dx=X1*Y;dy=X*Y1
    W=np.stack([dX*Y/lam,X*dY/lam],axis=-1)
    UXX=-a*(a+1.)*Q/lam
    UYY=-b*(b+1.)*Q/lam
    UXY=dX*Y1/lam
    UYX=X1*dY/lam
    return Q,dx,dy,W,UXX,UXY,UYX,UYY
def gate(s,H,M,r,degree=4,jitter=1.e-6):
    """Gram through derivatives of the vector field, avoiding the local-score expansion."""
    t,w,P,grad,W,J=grid(r,degree)
    eig,V=np.linalg.eigh((M-H+(M-H).T)*.5)
    eff=H+(V*np.maximum(eig,0.))@V.T
    rho=softmax(w+AMP*t@s-.5*AMP**2*(t*(t@H)).sum(1))
    def dot(a,b):return a.T@(rho[:,None]*b)
    D=sum(dot(grad[:,:5,j],W[:,:,j])for j in (0,1))
    G=dot(J[0],J[0])+dot(J[3],J[3])+dot(J[1],J[2])+dot(J[2],J[1])
    for i in (0,1):
        for j in (0,1):
            G+=AMP**2*eff[i,j]*dot(W[:,:,i],W[:,:,j])
    diag=np.array([1./((2*(k-j)+1)*(2*j+1))for k in range(1,degree+1)for j in range(k+1)])
    reg=G+jitter*np.diag(diag)
    return np.linalg.solve(reg,D.T).T,rho@P[:,:5],np.linalg.cond(reg)
def run():
    import duo_physics as ph
    import duo_obs as obs
    import duo_precision as dp
    rows=[]
    for m,u in DEV:
        z=dev_high(m,u)
        b=seed(m,u,True)
        law=[]
        for i in range(8):
            d=ph.draws(256,K,m,b+i)
            t=z['theta'][256*i:256*(i+1)]
            y,_=ph.labels(d,m,t,fast=True)
            info=obs.teacher(d,m,y)
            law.append(info)
        L={k:np.concatenate([r[k]for r in law])for k in law[0]}
        order=dp.order(L['s'],L['H'])
        B,T=dp.gate(L,L['M'])
        ix=np.unique(np.r_[np.arange(9),np.argsort(order)[-10:],np.argsort(abs(B).max((1,2)))[-10:]])
        P,_,_,W,*_=fields(z['theta'][ix]/AMP,4)
        score=z['score'][ix]
        noise=P-AMP*(W*score[:,None,:]).sum(2)
        for j,i in enumerate(ix):
            a,tp,cond=gate(L['s'][i],L['H'][i],L['M'][i],int(1.5*order[i]))
            label=P[j,:5]-a@noise[j]
            err=abs(label-z['label_local4'][i]).max()
            val=dict(m=m,u=u,index=int(i),order=int(order[i]),condition=cond,
                    weight=abs(B[i]-a).max(),label=err,teacher=abs(T[i]-tp).max())
            rows.append(val)
        print(m,u,'worst',*[max(v[k]for v in rows)for k in ('condition','weight','label','teacher')],flush=True)
    save('duo_challenger_gate',rows)
if __name__=='__main__':run()
