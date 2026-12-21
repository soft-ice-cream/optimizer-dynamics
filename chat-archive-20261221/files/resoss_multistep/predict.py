"""Forecast gain K minus R using training data only. No outcome arrays opened here."""
from prefix import *
import time

def proj(t,x,y,U,lam):
    _,base=st.base(t,x,y)
    h,p,d,f,C,_=base
    D=U.shape[1]
    slopes=[];dz=[];outs=[];V=[]
    for u in U.T:
        A,T=st.unpack(u)
        slopes.append(x@A)
        _,(dh,do,dd,_) = st.derivative(u,base,x)
        dz.append(dh);outs.append(do);V.append(T[:-1])
    # Sample projected Hessian: softmax covariance plus logit second derivatives.
    slopes,dz,outs,V=[np.stack(z,axis=0) for z in (slopes,dz,outs,V)]
    G=np.einsum('nc,inc->ni',d,outs)
    weights=p[None,:,:]*(outs-np.sum(p[None,:,:]*outs,axis=2,keepdims=True))
    H=np.einsum('inc,jnc->nij',weights,outs)
    second=-2*h*f*(d@C[:-1].T)
    H+=np.einsum('inh,jnh->nij',second[None,:,:]*slopes,slopes)
    outpart=np.einsum('nc,jhc->jnh',d,V)
    tmp=np.einsum('inh,jnh->nij',dz,outpart)
    H+=tmp+tmp.transpose(0,2,1)
    assert np.max(np.abs(H.mean(0)-np.diag(lam)))<1.e-7
    assert np.max(np.abs(H-H.transpose(0,2,1)))<1.e-8
    return G,H

def moments(G,H,vel,beta,eta,steps=32,batch=32,drop=None,trace=False):
    # Augmented state (parameter shift, velocity, constant). Track M_K - M_R.
    n,d=G.shape
    lam=H.mean(0);g=G.mean(0)
    r=2*d+1
    C=np.zeros((d,r));C[:,:d]=lam;C[:,-1]=g
    B=np.vstack((np.eye(d),np.eye(d),np.zeros((1,d))))
    A=np.diag(np.r_[np.ones(d),np.full(d,beta),1.])-eta*B@C
    A[:d,d:2*d]+=beta*np.eye(d)
    Z=np.concatenate((H-lam,(G-g)[:,:,None]),axis=2)
    L=Z.reshape(n,-1)
    cov=(L.T@L/(n*batch)).reshape(d,d+1,d,d+1)
    if drop=='all':cov*=0.
    if drop=='cross':
        cov[:,-1,:,:-1]=0.
        cov[:,:-1,:,-1]=0.
    if drop=='curvature':
        cov[:,:-1,:,:]=0.
        cov[:,:,:,:-1]=0.
    op=cov.transpose(0,2,1,3).reshape(d*d,(d+1)**2)
    ini=np.r_[np.zeros(d),vel,1.]
    off=ini.copy();off[d]=0.
    M=np.outer(ini,ini)-np.outer(off,off)
    W=np.zeros((r,r));W[:d,:d]=lam*.5;W[:d,-1]=W[-1,:d]=g*.5
    ind=np.r_[np.arange(d),r-1]
    ix=np.ix_(ind,ind)
    out=[]
    for j in range(steps):
        noise=(op@M[ix].ravel()).reshape(d,d)
        M=A@M@A.T+eta**2*(B@noise@B.T)
        out.append(M.copy() if trace else (M*W).sum())
    return np.array(out)

def one(G,H,vel,beta,eta,steps=32):
    lam=H.mean()
    x=G.mean()/lam
    a=1+beta-eta*lam
    d=beta-a*a/4
    q1=x*x-a*x*(x-vel)+beta*(x-vel)**2
    q2=x*x-a*x*x+beta*x*x
    traj=[]
    p=np.array([x-vel,x])
    now=np.array([x,x])
    for j in range(steps):
        now,p=a*now-beta*p,now
        traj.append(.5*lam*(now[0]**2-now[1]**2))
    add=np.array(traj)
    if d<=0:return add,add.copy(),add.copy(),np.nan
    t=np.arange(1,steps+1)
    phi=np.arccos(a/(2*np.sqrt(beta)))
    z=beta/(2*d)
    avg=.5*lam*z*(q1-q2)*beta**t
    avg_mult=.5*lam*z*(q1-q2)*(beta+eta**2*z*H.var()/32.)**t
    # Retaining phase yields the exact ADD contrast; independent check by complex coordinates.
    c=np.exp(1j*phi)
    def coef(y):return (x-2j*(a*x*.5-beta*y)/(2*np.sqrt(d)))**2
    z0=coef(x-vel)-coef(x)
    test=avg+.25*lam*beta**t*np.real(z0*c**(2*t))
    assert np.allclose(test,add,atol=1.e-11,rtol=1e-8)
    return add,avg,avg_mult,phi

def full(t,v,u,beta,eta,x,y):
    def run(w):
        a=t.copy()
        val=[]
        for h in range(32):
            w=beta*w-eta*st.base(a,x,y)[0]
            a=a+w
            # Log-sum-exp CE on the training set.
            A,C=st.unpack(a)
            o=np.tanh(x@A)@C[:-1]+C[-1]
            s=o-o.max(1,keepdims=True)
            val.append((np.log(np.exp(s).sum(1))-(s*y).sum(1)).mean())
        return np.array(val)
    return run(v)-run(v-u*(u@v))
def calc(f,x,y):
    with np.load(f)as z:
        t,v,U,lam=[z[k]for k in ('t','v','U','lam')]
        beta,eta=float(z['beta']),float(z['eta'])
    G,H=proj(t,x,y,U,lam)
    vel=U.T@v
    oneg,oneh=G[:,:1],H[:,:1,:1]
    add,phase,amp,angle=one(oneg,oneh,vel[0],beta,eta)
    multi=moments(G,H,vel,beta,eta)
    single=moments(oneg,oneh,vel[:1],beta,eta)
    zero=moments(G,H,vel,beta,eta,drop='curvature')
    assert np.allclose(zero,add,atol=1e-9,rtol=1.e-7)
    uncorr=moments(G,H,vel,beta,eta,drop='cross')
    det=full(t,v,U[:,0],beta,eta,x,y)
    assert all(np.isfinite(a).all() for a in [add,phase,multi,single,uncorr,det])
    np.savez(OUT/f.name.replace('s_','p_'),add=add,phase=phase,amp=amp,single=single,
             multi=multi,uncorr=uncorr,det=det,phi=angle,lam=lam,vel=vel)
if __name__=='__main__':
    w,n=map(int,sys.argv[1:])
    tic=time.perf_counter()
    with np.load(OUT/'digits.npz')as z:x,y=z['x'],z['y']
    for r in range(w,R,n):
        for m in range(3):
            for k in st.CHECK:calc(OUT/f's_{r}_{m}_{k}.npz',x,y)
        print(r,round(time.perf_counter()-tic,1),flush=True)
