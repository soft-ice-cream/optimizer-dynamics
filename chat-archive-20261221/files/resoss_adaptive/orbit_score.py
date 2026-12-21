"""Marginal densities for multiple Fejer-gated experts with a shared angle grid."""
from orbit_analytic import *
from orbit_net import infer
from phaseop_likelihood import natural as natural4
from math import log,exp
@njit
def _logscore(Y,ang,shift,prior,W,F,start,weights,bound,cut):
    """Use one uniform upper bound to discard negligible far angles.

    For all components, log N without the universal normalizing constant
    is at most 0.5 log det(P) - 0.5 lambda_min(P) dist(x,mu)^2.
    A lower bound on every mixture is obtained by retaining at the best
    anchor angle the least favorable component within all experts.
    """
    n,rep=Y.shape[:2]
    M=len(start)-1
    out=np.empty((n,rep,M));used=np.zeros((n,rep),np.int64)
    X=np.empty((len(ang),4));z=np.empty(len(ang))
    ids=np.empty(len(ang),np.int64)
    buf=np.empty(len(ang)*(start[-1]-start[0]))
    for a in range(n):
        for r in range(rep):
            u,v,x,y=Y[a,r]
            mx=-np.inf;best=0
            for j in range(len(ang)):
                p=ang[j,0]*u-ang[j,1]*v-shift[a,0,j]
                q=ang[j,1]*u+ang[j,0]*v-shift[a,1,j]
                h=ang[j,2]*x-ang[j,3]*y-shift[a,2,j]
                b=ang[j,3]*x+ang[j,2]*y-shift[a,3,j]
                d2=0.
                for i in range(4):
                    f=W[a,i,0]*p+W[a,i,1]*q+W[a,i,2]*h+W[a,i,3]*b
                    X[j,i]=f;d2+=f*f
                z[j]=sqrt(d2)
                h0=prior[j]-.5*d2
                if h0>mx:mx=h0;best=j
            lower=np.inf
            p,q,h,b=X[best]
            for j in range(start[-1]):
                f=F[a,j]
                t=f[0]+p*(f[1]+f[5]*p+f[9]*q+f[10]*h+f[11]*b)
                t+=q*(f[2]+f[6]*q+f[12]*h+f[13]*b)+h*(f[3]+f[7]*h+f[14]*b)+b*(f[4]+f[8]*b)
                lower=min(lower,t+prior[best])
            keep=0
            for j in range(len(ang)):
                upper=prior[j]+bound[a,0]-.5*bound[a,1]*max(0.,z[j]-bound[a,2])**2
                if cut<=0. or upper>=lower-cut:
                    ids[keep]=j;keep+=1
            used[a,r]=keep
            for k in range(M):
                mx=-np.inf;count=0
                for pos in range(keep):
                    j=ids[pos]
                    p,q,h,b=X[j]
                    for s in range(start[k],start[k+1]):
                        f=F[a,s]
                        t=f[0]+prior[j]+weights[j,s]+p*(f[1]+f[5]*p+f[9]*q+f[10]*h+f[11]*b)
                        t+=q*(f[2]+f[6]*q+f[12]*h+f[13]*b)+h*(f[3]+f[7]*h+f[14]*b)+b*(f[4]+f[8]*b)
                        buf[count]=t;count+=1
                        mx=max(mx,t)
                z0=0.
                for j in range(count):
                    if buf[j]>mx-60.:z0+=exp(buf[j]-mx)
                out[a,r,k]=mx+log(z0)
    return out,used
def coef_set(v):
    if v.ndim==2:v=v[:,None]
    n,J=v.shape[:2]
    u,V=invert(v.reshape(-1,14))
    C=V+np.eye(4)-outer(u,u)
    return natural4(u,C).reshape(n,J,15)
@lru_cache(30)
def mark_weights(d,size,radius,groups):
    ang,U,prior=grid(d,size,radius)
    phi=np.linspace(-radius,radius,size+1)*clock_std(d) if d.nu else np.zeros(1)
    w=[];ptr=[0]
    for J in groups:
        # Absolute square of the finite Fourier series avoids sign roundoff.
        z=np.exp(2j*(phi[:,None]-np.pi*np.arange(J)[None,:]/J))
        A=abs(sum(z**l for l in range(J))/J)**2
        A=A/A.sum(1,keepdims=True)
        w.append(np.log(np.maximum(A,1.e-280)));ptr.append(ptr[-1]+J)
    return ang,U,prior,np.array(ptr,dtype=np.int64),np.ascontiguousarray(np.hstack(w))
def terms(F):
    n,D=F.shape[:2]
    q=F.reshape(-1,15)
    P=np.zeros((len(q),4,4));ii=np.arange(4)
    P[:,ii,ii]=-2.*q[:,5:9]
    P[:,TRI[0],TRI[1]]=P[:,TRI[1],TRI[0]]=-q[:,9:15]
    u=np.linalg.solve(P,q[:,1:5,None])[:,:,0]
    eig=np.linalg.eigvalsh(P)
    if eig.min()<=0.:raise ArithmeticError('Covariance')
    det=.5*np.log(eig).sum(1)
    return np.column_stack([det.reshape(n,D).max(1),eig[:,0].reshape(n,D).min(1),np.sqrt(inner(u,u)).reshape(n,D).max(1)])
def marginal(a,Y,d,pred,size=None,radius=9.,cut=52.):
    if size is None:size=mesh(d)
    F=[coef_set(v)for v in pred.values()]
    dims=tuple(v.shape[1]for v in F)
    F=np.ascontiguousarray(np.concatenate(F,axis=1))
    ang,H,w,ptr,gate=mark_weights(d,size,radius,dims)
    z=stack(a['last'])+a['bias']
    shift=z[:,:,None]+(a['D'].reshape(4*len(z),-1)@H.T).reshape(len(z),4,-1)
    ll,ct=_logscore(Y,ang,shift,w,a['W'],F,ptr,gate,terms(F),cut)
    idx=np.linalg.slogdet(a['L'])[1]+2.*np.log(2.*np.pi)
    return ll-idx[:,None,None],ct/len(ang)
def direct(q,Y,d,v,size,radius):
    from phaseop_likelihood import _density
    if v.ndim==2:v=v[:,None]
    J=v.shape[1]
    A,H,w,pt,weight=mark_weights(d,size,radius,(J,))
    C=stack(q['last'])+q['bias']
    shift=C[:,:,None]+q['D']@H.T
    F=coef_set(v)
    ll=[]
    for j in range(J):
        ll.append(_density(Y,A,shift,w+weight[:,j],q['W'],F[:,j:j+1])[:,:,0])
    idx=np.linalg.slogdet(q['L'])[1]+2.*np.log(2.*np.pi)
    return logsumexp(ll,axis=0)-idx[:,None]
def check():
    from orbit_data import orbitfile
    from orbit_check import direct as valref
    rows=[]
    for j,k in enumerate('ABCDG'):
        d=DESIGNS[k];s=3941000000+10000*j
        z,t=conditions(40,s)
        g,a=input_data(z,t,d)
        Y=stack(physical(z,t,*draws(len(z),d,s+600),d,False)['end'])[:,None]
        rng=np.random.default_rng(s+900)
        v=rng.normal(size=(len(z)*5,14))*.22
        F=transform(v).reshape(len(z),5,14)
        pred=dict(anchor=np.zeros_like(F[:,0]),repeat=np.zeros_like(F[:,:3]),anal=pure(g,a,d,5),learnt=F)
        size=mesh(d)
        ll,keep=marginal(a,Y,d,pred,size,9.)
        ref=np.stack([direct(a,Y,d,v,size,9.)for v in pred.values()],axis=-1)
        err=abs(ref-ll).max()
        full,_=marginal(a,Y,d,pred,size,9.,0.)
        tail=abs(full-ll).max()
        same=abs(ll[:,:,0]-ll[:,:,1]).max()
        assert max(tail,err,same)<1.e-8
        row=dict(group=k,direct=err,prune=tail,constant=same,keep=keep.mean())
        rows.append(row);print(row,flush=True)
    save('orbit_score_check',rows)
if __name__=='__main__':check()
