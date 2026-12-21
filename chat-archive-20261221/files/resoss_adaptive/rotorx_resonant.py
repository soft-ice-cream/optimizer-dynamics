"""Shared phase covariance in two harmonic orders with colored sensor noise.

Only observed complex records are passed to this module. No drift, sensor
covariance, angular trajectory or gain appears in the training statistic.
"""
from rotorx_core import *
from functools import lru_cache
def geometry(m,t,p,d):
    # First-order lag 2m and lag 2 at order m rotate equally.
    # Lag 2m-2 paired with lag 0 leaves the same Gaussian contraction.
    n=2*m
    if p<2 or not(d<=-3 or d>=n+p+1 or p+1<=d<=n-3):raise ValueError((m,p,d))
    ticks=[t,t+n,t+p,t+p+n,t-1,t+1,t+d,t+d+2,t+n-2,t+p+n-2]
    if min(ticks)<0:raise ValueError(ticks)
    a={t,t+n,t+p,t+p+n}
    b={t-1,t+1,t+d,t+d+2}
    if a&b or {t,t+n-2,t+p,t+p+n-2}&{t-1,t+d}:raise ArithmeticError(ticks)
    return ticks
@lru_cache(None)
def designs(m,h=H):
    if m not in (2,3,4):raise ValueError(m)
    n=2*m
    configs=[]
    for p in range(2,h):
        for d in range(-h,h):
            if not(d<=-3 or d>=n+p+1 or p+1<=d<=n-3):continue
            for t in range(max(1,-d),h-max(n+p,d+2)):
                ticks=geometry(m,t,p,d)
                if max(ticks)>=h:raise ArithmeticError(ticks)
                configs.append((t,p,d))
    if not configs:raise ValueError('history too short for centered moments')
    return np.array(configs)
def links(x,l):
    h=x.shape[1]
    return x[:,l:]*x[:,:h-l].conj()
def observed(x,y,m,split=False,flips=True):
    """[records, frames, sensors] per band. Return dimensionless quartics."""
    n,h,p=x.shape
    if x.shape[:2]!=y.shape[:2]or not all(np.iscomplexobj(z)and np.isfinite(z).all()for z in (x,y)):
        raise ValueError('two complex orders')
    if split and(p!=y.shape[2]or p<2):raise ValueError('matched sensors')
    t,u,d=designs(m,h).T
    def one(a,b):
        def field(z):return (z.sum(2,keepdims=True),z)if split else(z.sum(2,keepdims=True),)
        out=[]
        for X,Y,A,B in zip(field(links(a,2*m)),field(links(b,2)),field(links(a,2*m-2)),field(links(b,0))):
            dx=X[:,t]-X[:,t+u]
            dy=Y[:,t-1]-Y[:,t+d]
            da=A[:,t]-A[:,t+u]
            db=B[:,t-1]-B[:,t+d]
            out.append(((dx*dy.conj()).sum(2),(da*db.conj()).sum(2)))
        w=np.stack([np.stack(z,axis=-1)for z in out],axis=2)
        if split:w[:,:,1]=w[:,:,0]-w[:,:,1]
        return w
    direct=one(x,y)
    if flips:direct=np.concatenate([direct,one(x[:,::-1],y[:,::-1]).conj()],axis=1)
    return direct
def candidates(x,y,m):
    terms=observed(x,y,m)[:,:,0]
    n,h,p=x.shape
    G=links(x,2*m).sum(2);A=links(x,2*m-2).sum(2)
    Y=links(y,2).sum(2);B=links(y,0).sum(2)
    # One-sided moment with unmatched start weights.
    t=np.arange(3,h-2*m)
    a=G[:,t]*(Y[:,t-1]-Y[:,t-3]).conj()
    b=A[:,t]*(B[:,t-1]-B[:,t-3]).conj()
    return dict(raw=(a-b).mean(1),plain=a.mean(1),centered=(terms[:,:,0]-terms[:,:,1]).mean(1),
             nocorrection=terms[:,:,0].mean(1),single=terms[:,0,0]-terms[:,0,1],
             full=terms[:,:,0]-terms[:,:,1])
def shift_rows(h,index):
    z=np.zeros((len(index),h))
    for i,j in enumerate(index):z[i,j]=1.
    return z
@lru_cache(None)
def tangent(m,h=H):
    """First-order perturbations about a unit stationary carrier."""
    t,p,d=designs(m,h).T
    def row(index):return shift_rows(h,index)
    def X(l,s):return row(t+l)-row(t+p+l)+s*(row(t)-row(t+p))
    def Y(l,s):return row(t-1+l)-row(t+d+l)+s*(row(t-1)-row(t+d))
    radial=np.einsum('ni,nj->nij',X(2*m,1),Y(2,1))-np.einsum('ni,nj->nij',X(2*m-2,1),Y(0,1))
    phase=np.einsum('ni,nj->nij',X(2*m,-1),Y(2,-1))
    def both(z):return np.concatenate([z,z[:,::-1,::-1]])
    R,P=both(radial),both(phase)
    K=np.minimum.outer(np.arange(h),np.arange(h))
    if abs(np.sum(P*K,axis=(1,2))-1.).max()>1.e-11:raise ArithmeticError('overlap')
    if abs(P.sum(1)).max()+abs(P.sum(2)).max()+abs(R.sum(1)).max()+abs(R.sum(2)).max()>1.e-11:
        raise ArithmeticError('constant')
    # For stationary proper real cross-covariance, each individual
    # lag coefficient must vanish in the sum of the two contractions.
    for j in range(1-h,h):
        if np.max(abs(np.trace(R+P,axis1=1,axis2=2,offset=j)))>1.e-11:raise ArithmeticError(('proper',j))
    return R,P
@lru_cache(None)
def design_weight(m,h=H,ratio=1.,ridge=1.e-7):
    R,P=tangent(m,h)
    K=np.minimum.outer(np.arange(h),np.arange(h))
    A=np.eye(h)+ratio*K
    B=np.eye(h)+ratio*(m*m)*K
    C=ratio*m*K
    # Independent radial white noise and a common Brown phase.
    # Cov[x^T M y,x^T N y] = <M,A N B + C N^T C>.
    V=(R.reshape(len(R),-1)@R.reshape(len(R),-1).T
       +P.reshape(len(R),-1)@(A@P@B+C@P.transpose(0,2,1)@C).reshape(len(P),-1).T)
    if np.max(abs(V-V.T))>1.e-7:raise ArithmeticError('covariance')
    w=np.linalg.solve(V+ridge*np.eye(len(P))*np.mean(np.diag(V)),np.ones(len(P)))
    w/=w.sum()
    return w,V
def moments(x,y,m,split=False,ratio=1.):
    z=observed(x,y,m,split)
    g=z[...,0]-z[...,1]
    weight=design_weight(m,x.shape[1],ratio)[0]
    return dict(uniform=g.mean(1),physical=np.einsum('nij,i->nj',g,weight),
                uncorrected=z[...,0].mean(1),control=z[...,1].mean(1))
if __name__=='__main__':
    for m in (2,3,4):
        w,v=design_weight(m)
        print(m,designs(m).shape,w@v@w,v.mean(),np.linalg.matrix_rank(v))
