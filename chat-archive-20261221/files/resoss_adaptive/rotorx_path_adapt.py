"""Laplace-centered integration of the reduced phase path.

The mode and Hessian are used for a change of variables only. The final
weights use the full likelihood and the exact normal density ratio.
"""
from rotorx_path import *
from scipy.special import logsumexp
def channel(p,M,u,h):
    v=p*char(-(M@u))
    s=v.sum(1);n=p.shape[1]
    d=n+h-abs(s)**2
    return v,s,d,-n*np.log(d)
def slope(chan,M):
    v,s,d,ell=chan
    n=v.shape[1]
    a=(2*n/d)[:,None]*(s.conj()[:,None]*v)
    return a.imag@M,a
def hessian(chan,a,w,M):
    v,s,d,_=chan
    n=v.shape[1]
    k=w*(2.*n/d)
    Q=(v.real.T*k)@v.real+(v.imag.T*k)@v.imag
    diag=np.sum(w[:,None]*a.real,axis=0)
    Q[np.arange(n),np.arange(n)]-=diag
    Q+=(a.imag.T*(w/n))@a.imag
    return M.T@Q@M
def system(args,u,full=True):
    x,y,X,Y,prior,h=args
    vx=channel(x,X,u,h)
    vy=channel(y,Y,u,h)
    l=vx[-1]+vy[-1]+prior
    top=l.max();w=np.exp(l-top);total=w.sum()
    obj=top+np.log(total)-.5*np.dot(u,u)
    if not full:return obj
    w/=total
    sx,ax=slope(vx,X);sy,ay=slope(vy,Y)
    s=sx+sy
    gradient=w@s
    C=s-gradient
    L=hessian(vx,ax,w,X)+hessian(vy,ay,w,Y)+(C.T*w)@C
    return obj,gradient-u,L-np.eye(len(u))
def preference(hist,current,m,t,N,h,prior,X,Y,limit):
    x=np.r_[hist[:,0],current]
    y=hist[:,1]
    x=x/(np.linalg.norm(x)or 1.)
    y=y/(np.linalg.norm(y)or 1.)
    grid=phases(N,t)
    idx=(np.arange(N)*m)%N
    ex=abs(np.fft.fft(x[:H],n=N)+x[H]*grid[:,H])**2
    ey=abs(np.fft.fft(y,n=N)[idx])**2
    ell=-(H+1)*np.log(H+1+h-ex)-H*np.log(H+h-ey)+np.log(prior)
    keep=ell>=ell.max()-limit
    return x*grid[keep],y*grid[idx[keep],:H],X,Y[:H],np.log(prior[keep]),h
def optimize(args,steps=6,floor=.3):
    D=args[2].shape[1]
    u=np.zeros(D)
    for j in range(steps+1):
        value,grad,Hess=system(args,u)
        if j==0:start=value
        lower,U=np.linalg.eigh(-Hess)
        lam=np.maximum(floor,lower)
        step=U@((U.T@grad)/lam)
        norm=np.linalg.norm(step)
        if j==steps or norm<1.e-4:break
        step/=max(1.,norm/3.)
        for _ in range(10):
            proposal=u+step
            v=system(args,proposal,False)
            if v>=value:
                u=proposal
                break
            step*=.5
        else:break
    V=(U/lam)@U.T
    # Cholesky retains the leading, high-dispersion coordinates in the
    # first dimensions of the normal rule.
    return u,np.linalg.cholesky(V),dict(improvement=value-start,distance=np.linalg.norm(u),
            steps=j,gradient=np.linalg.norm(grad),smallest=lower.min(),biggest=lower.max())
def adapted_one(hist,current,m,t,N,h,q,X,Y,prior,half=32,seed=2300840000,
                tolerance=1.e-6,limit=16.,inflate=1.,steps=6,extra=False):
    args=preference(hist,current,m,t,N,h,prior,X,Y,limit)
    u,L,stats=optimize(args,steps)
    L*=inflate
    z,w=rule(X.shape[1],half,seed)
    samples=z@L.T+u
    correction=.5*(np.einsum('ij,ij->i',z,z)-np.einsum('ij,ij->i',samples,samples))
    correction+=np.log(np.diag(L)).sum()
    lweight=np.log(w)+correction
    total=logsumexp(lweight)
    weights=np.exp(lweight-total)
    angles=(samples@X.T,samples@Y.T)
    high=observe(hist[None],np.array([current]),m,t,N,h,weights,angles,prior[None],tolerance,limit,w)
    high['logmass']+=total
    high.update({k:np.array([v])for k,v in stats.items()})
    return (high,args,u,L)if extra else high
def adapted(hist,ref,m,gap,q,step=.2,fold=None,kind='brown',c=1.,half=32,
            seed=2300840000,N=4096,tolerance=1.e-6,limit=16.,remove=True,h=.08,inflate=1.,steps=6):
    if q<=0. or gap not in HORIZONS or len(hist)!=len(ref)or m not in (2,3,4):raise ValueError
    t=H-1+gap
    x,y,velocity=decompose(t,kind,c,remove)
    if not x.shape[1]:raise ValueError('Use finite() for pure velocity uncertainty')
    X=x*np.sqrt(q);Y=y*(m*np.sqrt(q))
    p=blur(step,N,q*velocity)if fold is not None else np.ones((1,N))
    out=[]
    for j in range(len(ref)):
        density=p[fold[j]]if fold is not None else p[0]
        out.append(adapted_one(hist[j],ref[j],m,t,N,h,q,X,Y,density,half,seed,tolerance,limit,inflate,steps))
    return mixed(out)
def differences():
    from rotorx_prior_data import active_rows
    d,fold=active_rows('rotor',4)
    rows=[]
    q=.00032
    x,y,v=decompose(19,'brown',1.)
    b=blur(.2,4096,q*v)
    X=x*np.sqrt(q);Y=y*(4.*np.sqrt(q))
    rng=np.random.default_rng(2300848001)
    for j in range(0,len(fold),257):
        args=preference(d['hist'][j],d['ref'][j,-1],4,19,4096,.08,b[fold[j]],X,Y,18.)
        u=rng.normal(size=X.shape[1])
        e=1.e-5
        D=np.eye(len(u))*e
        val,g,Hess=system(args,u)
        plus=[system(args,u+v)for v in D]
        minus=[system(args,u-v)for v in D]
        fd1=np.array([(a[0]-b0[0])/(2.*e)for a,b0 in zip(plus,minus)])
        fd2=np.array([(a[1]-b0[1])/(2.*e)for a,b0 in zip(plus,minus)])
        rows.append(dict(j=j,gradient=abs(fd1-g).max(),hessian=abs(fd2-Hess).max()))
    print('gradient',max(r['gradient']for r in rows),'Hessian',max(r['hessian']for r in rows))
    if max(max(r['gradient'],r['hessian'])for r in rows)>1.e-5:raise ArithmeticError(rows)
    write('laplace_check',rows)
if __name__=='__main__':differences()
