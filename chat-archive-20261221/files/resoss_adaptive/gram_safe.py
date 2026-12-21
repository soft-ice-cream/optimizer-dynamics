"""Protect against a single dangerous inverse by centering at the working optimum."""
from gram_fit import *
def matrix(S,T,A,X,W,R,ref,control='adaptive'):
    if control=='path':return S,T
    if control=='unit':return S-A-X,T-W-R
    if control!='adaptive':raise KeyError(control)
    M=S.copy();B=T.copy()
    for l,h in split(len(S)):
        a=weights(S[l],T[l],A[l],X[l],W[l],R[l],ref,cap=1.)
        M[h]-=a[2]*A[h]+a[3]*X[h]
        B[h]-=a[0]*W[h]+a[1]*R[h]
    return M,B
def factors(ref,prior):
    t,U=np.linalg.eigh(.5*(ref+ref.T))
    if t.min()<=0:raise ArithmeticError('Singular reference')
    Q=(U/np.sqrt(t))@U.T
    v=Q@(Q@prior)
    return Q,v
def centered(M,B,ref,prior,floor=.5,kappa=2.,block=False):
    """Truncate the RELATIVE curvature only on the incremental update.
    Shrink the whitened score according to its total standard error.
    """
    Q,v=factors(ref,prior)
    err=(B-M@v)@Q
    n,p=err.shape
    if n<2:raise ValueError(n)
    if block:
        if n%8:raise ValueError('Divisibility by 8')
        err=err.reshape(8,n//8,p).mean(1)
        n=8
    d=err.mean(0)
    noise=np.sum((err-d)**2)/(n*(n-1))
    strength=d@d
    energy=max(strength,np.finfo(float).tiny)
    rho=max(0.,1.-kappa*noise/energy)
    q=Q@M.mean(0)@Q
    t,u=np.linalg.eigh(.5*(q+q.T))
    cap=np.maximum(t,floor)
    w=rho*Q@(u@((u.T@d)/cap))
    return v+w,dict(hit=int(t[0]<floor),mine=t[0],rho=rho,noise=noise,strength=strength,
                     shift=abs(w).max())
def diagnose(i,u,n=1024):
    from gram_study import CASES,seed,path,MODEL_NAMES
    from gram_budget import moment
    from period_store import load
    K,m,la=CASES[i]
    x=load(path(i,u))
    size=2**int(np.log2(min(n,256,16384//K)))
    rows=[]
    ref,prior=law(K,m,la)
    q=x['m5'][0];r=x['b5'][0]
    get=lambda w:w@(2.*r-q@w)
    for j in (0,1):
        base=seed(i,u)+j*1024//size
        data=[moment('adaptive',K,m,la,size,base+l)for l in range(n//size)]
        z=[np.concatenate(l)for l in zip(*data)]
        M,B=matrix(*z,ref)
        v,h,_=solve(M.mean(0),B.mean(0),ref)
        old=x[f'w5_{n}'][j,MODEL_NAMES.index('adaptive')]
        assert abs(old-v).max()<1.e-7
        for scale in (0.,.5,1.,2.,4.):
            t,ds=centered(M,B,ref,prior,kappa=scale)
            rows.append(dict(i=i,u=u,j=j,n=n,key=scale,original=get(old),new=get(t),
              analytic=get(np.linalg.solve(ref,prior)),**ds))
    return rows
def dev():
    from gram_finite import main_data,CASES
    rows=[]
    for i,(K,m,la)in enumerate(CASES):
        old,z=main_data(i,4096)
        ref,prior=law(K,m,la)
        V=old['A'],old['T'],*[z[k] for k in ('A','X','W','R')]
        for n in (128,512,1024):
            for u in range(4096//n):
                j=np.arange(4096)//n==u
                a=old['A'][~j].mean(0);b=old['T'][~j].mean(0)
                get=lambda v:v@(2.*b-a@v)
                q=[x[j]for x in V]
                for ctrl in ('adaptive','path','unit'):
                    M,B=matrix(*q,ref,control=ctrl)
                    v,h,_=solve(M.mean(0),B.mean(0),ref)
                    for k in (0.,.5,1.,2.,4.):
                        w,info=centered(M,B,ref,prior,kappa=k)
                        rows.append(dict(i=i,K=K,m=m,la=la,n=n,u=u,ctrl=ctrl,k=k,gain=get(w),
                             old=get(v),prior=get(np.linalg.solve(ref,prior)),**info))
        print(i,flush=True)
    save('gram_safe_dev',rows)
if __name__=='__main__':
    if sys.argv[1]=='dev':dev()
    elif sys.argv[1]=='check':
        rows=diagnose(3,8)+diagnose(4,8)+diagnose(3,2)+diagnose(13,8)
        save('gram_safe_diagnose',rows)
        for x in rows:
            if x['key']==2.:print(x)
    else:raise KeyError
