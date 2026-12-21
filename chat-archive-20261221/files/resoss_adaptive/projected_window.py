"""A variational projection of the observation-window likelihood, with optional short residual summaries.
For fixed design, compress each clock hypothesis to one scalar contrast and the orthogonal bins.
"""
from sideband import *
def time_filter(m,r):
    n,T,d=m.shape
    return (m.transpose(0,2,1).reshape(-1,T)@r).reshape(n,d,T).transpose(0,2,1)
def prep(y,eps):
    f=fetch(y,eps)
    r=f['r']
    t=f['t']
    psi=np.angle(f['h'][:,1:]*f['h'][:,:-1].conj())
    e=f['d'].copy()
    rm=.5*(r[:,1:]+r[:,:-1])
    e[:,:,::2]+=eps*(GAM*rm-.5*R/rm)
    alt=e.copy()
    alt[:,:,3]=rm[:,:,1]*(2*t[:,:,0]+psi)
    mg=.5*eps*(f['g'][:,:-1]+f['g'][:,1:])
    cycles=y.shape[1]
    theta=np.arange(1,cycles)*np.pi/cycles
    eig=2-2*np.cos(theta)
    U=np.sin(theta[:,None]*np.arange(1,cycles))/np.sqrt(.5*cycles)
    curve=time_filter(mg,U)
    var=R*eps+f['v'][:,None]*eig
    noise=eps*f['speed']
    base=r.mean(1)
    a,b=base.T
    def cfg(shared):
        D=time_filter(alt if shared else e,U)
        S=var+noise[:,None]*a[:,None]**2
        T=var+noise[:,None]*4*b[:,None]**2
        B=2*noise[:,None]*a[:,None]*b[:,None] if shared else 0.
        det=S*T-B*B
        c=(eps*1.3)**2/3.
        h=b[:,None]*U.sum(0)
        w=(c/(1+c*(S*h*h/det).sum(1)))[:,None]
        def apply(X):
            Y=X/var[:,:,None]
            u=X[:,:,1];v=X[:,:,3]
            x=(T*u-B*v)/det
            z=(S*v-B*u)/det
            q=w*(z*h).sum(1)[:,None]
            Y[:,:,1]=x+B*h/det*q
            Y[:,:,3]=z-S*h/det*q
            return Y
        log=-.5*((D*apply(D)).sum((1,2))+np.log(det).sum(1)-np.log(w[:,0]))
        u=apply(curve)
        w0=time_filter(u,U.T)
        a0=(u*D).sum((1,2));b0=(u*curve).sum((1,2))
        return w0,log,a0,b0
    return f,cfg(False),cfg(True)
def weights(w,f):
    v=mat(tr(f['rot'][:,:-1]),w)
    r=mat(tr(f['rot'][:,1:]),w)
    zero=np.zeros((len(v),1,4))
    return np.concatenate([np.concatenate([v,zero],1),np.concatenate([zero,r],1)],2)
def project(y,f,cfg,eps,shared,p,physical=True,diag=False):
    M,Y,A=expectations(y,f,eps,p,physical)
    S=diffusion(f,eps,shared,f['speed'])
    C=calculate(f,S,f['v'],eps,p,R,physical)
    v,log,a0,b0=cfg
    w=weights(v,f)
    var=np.einsum('nti,ntij,ntj->n',w,C[:,:,:8,:8],w)
    gain=np.einsum('nti,ntij->ntj',w,C[:,:,:8,8:])
    E=M[:,:,8:]
    U=C[:,:,8:,8:]
    if diag:
        # Row-sum majorizer. Dropping off-diagonal covariance alone can make the Schur complement indefinite.
        prec=1./np.abs(U).sum(axis=-1)
        cond=gain*prec
        G=np.sum(tr(E)@(prec[:,:,:,None]*E),axis=1)
        det=np.log(1./prec).sum((1,2))
    else:
        inv=np.linalg.inv(U)
        cond=mat(inv,gain)
        G=np.sum(tr(E)@inv@E,axis=1)
        det=np.linalg.slogdet(U)[1].sum(1)
    s=var-(cond*gain).sum((1,2))
    assert (s>0.).all()
    m=M[:,:-1,:4]+M[:,1:,4:8]
    m[...,0]+=A if shared else Y
    d=np.einsum('nti,ntij->nj',v,m)
    l=d-np.einsum('nti,ntij->nj',cond,E)
    H=G+l[:,:,None]*l[:,None,:]/s[:,None,None]
    out=convert(H,det+np.log(s),eps)
    out[:,0]=log
    return out
def values(y,eps,p=5,ph=True,diag=False):
    f,ind,com=prep(y,eps)
    z=np.stack([project(y,f,ind,eps,False,p,ph,diag),project(y,f,com,eps,True,p,ph,diag)],1)
    old=np.stack([np.column_stack(ind[1:]),np.column_stack(com[1:])],1)
    return z,old
def verify():
    y=sa.draw(96,947020000,.06,.5,view='raw')[:,0]
    yy=fetch(y,.06)
    err=0.;q=[]
    for p in (1,3,5,12):
        G=grid(y,yy,.06,p=p,physical=True)
        for diag in (False,True):
            v,o=values(y,.06,p,diag=diag)
            D=G[:,:,2]-v[:,:,2]
            err=max(err,-D.min())
            q.append(np.mean(v[:,:,2]/G[:,:,2]))
    print(err,q)
    assert err<1.e-8
    record('proj_window_check',dict(max_violation=err,mean_fraction=q))
if __name__=='__main__':verify()
