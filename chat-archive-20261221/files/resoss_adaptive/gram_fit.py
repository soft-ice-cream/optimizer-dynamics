"""Linear moments with cross-fitted correction of signal and design.
All branch weights are estimated without the observations they affect.
"""
from gram_sensor import *
def inv_floor(M,ref,frac=.08):
    w,U=np.linalg.eigh(.5*(M+M.T))
    q=max(1.e-7,float(np.linalg.eigvalsh(ref)[0])*frac)
    hit=int(w[0]<q)
    return (U/np.maximum(w,q))@U.T,hit,w[0]
def solve(A,T,ref):
    i,h,z=inv_floor(A,ref)
    return i@T,h,z
def weights(S,T,A,X,W,R,ref,ridge=.002,prior=1.,boost=None,metric='design',cap=1.75):
    """Regress the centered residual against vector-valued controls."""
    m=S.mean(0)
    P,_,_=inv_floor(m,ref)
    v=P@T.mean(0)
    if metric=='prior':P=np.linalg.inv(ref)
    H=np.stack([W,R,-A@v,-X@v],1)
    if boost is not None:H=np.concatenate([H,boost],axis=1)
    U=T-S@v
    U=U-U.mean(0)
    C=H-H.mean(0)
    cov=np.einsum('nkp,nlp->kl',C@P,C)/len(S)
    rhs=np.einsum('nkp,np->k',C@P,U)/len(S)
    pen=ridge*(np.maximum(np.diag(cov),0.)+.001)
    a0=np.zeros(len(pen))
    a0[:4]=prior
    alpha=np.linalg.solve(cov+np.diag(pen),rhs+pen*a0)
    return np.clip(alpha,-cap,cap)
def split(n,folds=2):
    if n%folds!=0 or folds<2:raise ValueError('Use balanced folds.')
    for j in range(folds):
        s=np.arange(n)
        yield s[s%folds!=j],s[s%folds==j]
def correct(S,T,A,X,W,R,h,alpha,boost=None):
    M=S[h].mean(0)-A[h].mean(0)*alpha[2]-X[h].mean(0)*alpha[3]
    B=T[h].mean(0)-W[h].mean(0)*alpha[0]-R[h].mean(0)*alpha[1]
    if boost is not None:B=B-alpha[4:]@boost[h].mean(0)
    return M,B
def fit_cv(S,T,A,X,W,R,ref,*,boost=None,folds=2,**kw):
    a=b=0.;weights_all=[]
    for l,h in split(len(S),folds):
        alpha=weights(S[l],T[l],A[l],X[l],W[l],R[l],ref,
             boost=None if boost is None else boost[l],**kw)
        m,v=correct(S,T,A,X,W,R,h,alpha,boost)
        a+=m/folds;b+=v/folds
        weights_all.append(alpha)
    w,k,z=solve(a,b,ref)
    return w,k,z,a,b,np.stack(weights_all)
def subset(d,q):
    return {k:v[q]for k,v in d.items()}
def experiment(data,v,p,n,opts):
    Mref,Bref=v
    ref=Mref[:p,:p]
    S=data['A'][:n,:p,:p];T=data['T'][:n,:p]
    A=data['a'][:n,:p,:p];X=data['b'][:n,:p,:p]
    W=data['c'][:n,:p];R=data['d'][:n,:p]
    names=['poisson','rb']
    boost=np.stack([T-data[k][:n,:p]for k in names],axis=1)if 'poisson'in data else None
    out={}
    for name,z in opts.items():
        if 'rule'in z:
            a=S.mean(0)
            k=z['rule']
            if k=='unit':a,b=correct(S,T,A,X,W,R,slice(n),np.ones(4))
            elif k=='unscaled':a,b=correct(S,T,A,X,W,R,slice(n),np.array([0.,1.,0.,1.]))
            elif k=='gradient':a,b=correct(S,T,A,X,W,R,slice(n),np.array([1.,1.,0.,0.]))
            elif k=='only_design':a,b=correct(S,T,A,X,W,R,slice(n),np.array([0.,0.,1.,1.]))
            elif k=='analytic':a,b=ref,Bref[:p]
            elif k in ('ant','ant2'):
                h=n//2 if k=='ant'else n
                a=(data['AZ'][:h,:p,:p]+S[:h]).mean(0)*.5
                b=data['ant'][:h,:p].mean(0)
            elif k=='frozen':
                a-=data['ca_static'][:n,:p,:p].mean(0)+data['ca_orthogonal'][:n,:p,:p].mean(0)
                b=T.mean(0)-data['cb_static'][:n,:p].mean(0)-data['cb_orthogonal'][:n,:p].mean(0)
            else:b=data[k][:n,:p].mean(0)
            w,l,m=solve(a,b,ref)
            out[name]=(w,l,m,a,b,np.zeros((2,4)))
        else:
            cfg=z.copy()
            use=cfg.pop('boost',False)
            out[name]=fit_cv(S,T,A,X,W,R,ref,boost=boost if use else None,**cfg)
    return out
def dev():
    from gram_dev import CASES
    from gram_finite import main_data
    rows=[]
    opts={k:dict(rule=k)for k in ('unit','T','poisson','analytic','ant')}
    opts.update(cv={},base=dict(ridge=.05),soft=dict(ridge=.02,prior=0.),relax=dict(ridge=.002,prior=0.),
       hybrid=dict(ridge=.01,prior=.5),extra=dict(boost=True,ridge=.01,prior=.5),strong=dict(boost=True,ridge=.05,prior=0.),
       more=dict(folds=4),keep=dict(metric='prior'),guard=dict(ridge=.01,prior=.5,cap=1.))
    for i,(K,m,la)in enumerate(CASES):
        start=time.perf_counter()
        d,v=main_data(i,4096)
        d.update(dict(zip('abcd',[v[x]for x in ('A','X','W','R')])))
        prior=law(K,m,la)
        n=512
        for u in range(4096//n):
            q=np.arange(4096)//n
            test=q!=u
            N=d['A'][test].mean(0);H=d['T'][test].mean(0)
            target=np.linalg.solve(N,H)
            z=experiment(subset(d,q==u),prior,5,n,opts)
            for key,(w,hit,e,A,b,alpha)in z.items():
                dw=w-target
                rows.append(dict(i=i,K=K,m=m,la=la,u=u,key=key,err=dw@N@dw,hit=hit,
                        target=target@N@target,gram=e,**{f'a{j}':alpha[:,j].mean()for j in range(4)}))
        save('gram_fit_dev',rows)
        print(i,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':dev()
