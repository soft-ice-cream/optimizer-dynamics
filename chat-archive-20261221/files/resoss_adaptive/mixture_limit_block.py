"""Within-period linear response proposal with block Cholesky conditioning.

The augmented conditional law, p/q ratio and estimands are those of
mixture_limit_mh. The linear Gaussian proposal now represents the actual
32-point geometry within each period and the nuisance-dependent slow drift.
"""
from common import np
from math import sqrt,log
from functools import lru_cache
from scipy.special import softmax,expit
from mixture_limit_mh import pool_data,impulse,_forward,model,S,njit,quadrature

@lru_cache(None)
def interval(m):
    # Exact nominal response of 16 demodulated displacements to the 32
    # microscopic kicks and angular increments within the same period.
    j=np.arange(S)
    omega=2*np.pi/S*np.array([1.,m])
    e=np.exp(1j*omega[:,None]*j)
    c=quadrature(m)
    coef=c[:,0]+1j*c[:,1]
    active=j[:,None]>j[None,:]
    u=2./np.sqrt(S)*np.sin(omega[:,None,None]*(j[:,None]-j[None,:]))*active
    heat=np.einsum('ij,ijk->ik',coef,u)
    base=np.sqrt(2./S)*coef
    real=-(base*e.imag)@active
    imag=-(base*e.real)@active
    return heat,np.stack([real,imag],axis=-1)

def geometry(x,m):
    angle=interval(m)[1]
    vh=interval(m)[0]
    ah=impulse(m)-vh
    vc=x.real[:,:,None]*angle[None,:,:,0]+x.imag[:,:,None]*angle[None,:,:,1]
    ac=(1j/np.sqrt(S))*x[:,:,None]-vc
    return ah,vh,ac,vc

def split(v):
    return np.stack([v.real,v.imag],axis=-1).reshape(v.shape[:-1]+(4,))

def merge(v):return v[...,::2]+1j*v[...,1::2]

def moments(geometry,nodes,sig,eps,m):
    ah,vh,ac,vc=geometry
    n,pool=nodes.shape[:2]
    def block(a):return np.stack([a.real,a.imag],axis=-2)
    def clock(z):
        return (block(z)*np.array([[1.,m]])[:,:,None,None]).reshape(n,4,S)
    a=clock(ac);h=clock(vc)
    mask=np.kron(np.eye(2),np.ones((2,2)))
    outer_mask=(mask[None,None,:,:]+nodes[:,:,3,None,None]*(1.-mask[None,None,:,:]))
    def build(G,heat,noise):
        y=(eps*nodes[:,:,2,None,None]*outer_mask)*G[:,None,:,:]
        for ell in (0,1):
            sl=slice(ell*2,ell*2+2)
            y[:,:,sl,sl]+=eps*nodes[:,:,ell,None,None]*heat[ell]
            y[:,:,sl,sl]+=noise*sig[:,None,ell,None,None]**2*np.eye(2)
        return y
    def dot(x,y):return x@y.swapaxes(-1,-2)
    A,H=block(ah),block(vh)
    diag=build(dot(a,a)+dot(h,h),dot(A,A)+dot(H,H),2.)
    sub=build(dot(a,h),dot(A,H),-1.)
    return diag,sub

def drift(x,a,m,theta,eps):
    speed=a[:,:,5,None]*np.array([1.,m])
    det=np.stack([np.zeros_like(a[:,:,4]),a[:,:,4]],axis=-1)
    d=eps*model.averaged(x,m)
    z=eps*x[:,None,:]*(-a[:,:,2:4]-.5*speed**2+1j*det)+theta[:,None,None]*d[:,None,:]
    return z,d

@njit
def _chain(diag,sub,r,offset,direction,solve):
    n,M=diag.shape[:2]
    K=r.shape[1]
    value=np.zeros((n,M,3))
    sol=np.empty((n,K,4)) if solve else np.empty((0,0,0))
    L=np.zeros((4,4));A=np.zeros((4,4))
    st=np.empty((4,2));B=np.empty((4,2))
    keep=np.empty((K,2,4,4)) if solve else np.empty((0,2,4,4))
    for i in range(n):
        for u in range(M):
            ell=score=info=0.
            for t in range(K):
                # A L_prev^T = sub. Work with the block subdiagonal A
                # and the diagonal block L of the full Cholesky factor.
                if t:
                    for j in range(4):
                        for l in range(4):
                            a=sub[i,u,j,l]
                            for k in range(l):a-=A[j,k]*L[l,k]
                            A[j,l]=a/L[l,l]
                for j in range(4):
                    b=r[i,t,j]-offset[i,u,j]
                    c=direction[i,j]
                    if t:
                        for k in range(4):
                            b-=A[j,k]*st[k,0]
                            c-=A[j,k]*st[k,1]
                    for l in range(j+1):
                        a=diag[i,u,j,l]
                        if t:
                            for k in range(4):a-=A[j,k]*A[l,k]
                        for k in range(l):a-=L[j,k]*L[l,k]
                        if j==l:
                            if not a>0.:raise ArithmeticError('Nonpositive conditional covariance.')
                            L[j,j]=sqrt(a)
                            ell+=log(a)
                        else:
                            L[j,l]=a/L[l,l]
                            b-=L[j,l]*B[l,0]
                            c-=L[j,l]*B[l,1]
                    B[j,0]=b/L[j,j];B[j,1]=c/L[j,j]
                    ell+=B[j,0]*B[j,0]
                    score+=B[j,0]*B[j,1]
                    info+=B[j,1]*B[j,1]
                    if solve:
                        sol[i,t,j]=B[j,0]
                        for k in range(4):
                            keep[t,0,j,k]=L[j,k]
                            keep[t,1,j,k]=A[j,k]
                for j in range(4):
                    st[j,0]=B[j,0];st[j,1]=B[j,1]
            if solve:
                for t in range(K-1,-1,-1):
                    for j in range(3,-1,-1):
                        a=sol[i,t,j]
                        if t+1<K:
                            for k in range(4):a-=keep[t+1,1,k,j]*sol[i,t+1,k]
                        for k in range(j+1,4):a-=keep[t,0,k,j]*sol[i,t,k]
                        sol[i,t,j]=a/keep[t,0,j,j]
            value[i,u,0]=-.5*ell
            value[i,u,1]=score
            value[i,u,2]=info
    return value,sol

def chain(diag,sub,z,offset,direction,solve=False):
    if solve and diag.shape[1]!=1:raise ValueError('Only one selected row for solve.')
    if diag.shape!=sub.shape or diag.shape[2:]!=(4,4) or offset.shape!=diag.shape[:2]+(2,) or z.shape[2:]!=(2,):
        raise ValueError('Invalid chain dimensions')
    if len(z)!=len(diag) or direction.shape!=(len(z),2):raise ValueError('Unmatched batch.')
    vals,sol=_chain(np.ascontiguousarray(diag),np.ascontiguousarray(sub),split(z),split(offset),split(direction),solve)
    if not np.isfinite(vals).all()or not np.isfinite(sol).all():raise ArithmeticError('Bad Gaussian solve.')
    return vals,merge(sol)

def coeff(row,m,eps):
    return np.sqrt(eps*row[:,:2]*row[:,2:4]),np.sqrt(eps)*row[:,5,None]*np.array([[1.,m]])

def path(heat,clock,geom,row,H,m,eps):
    # Frozen clean observations with a zero intercept. The observed period
    # includes within-period responses. H is the drift rate times epsilon.
    ah,vh,ac,vc=geom
    thermal,speed=coeff(row,m,eps)
    e=thermal[:,None,:]*np.einsum('nkij,ij->nki',heat,vh)
    e+=speed[:,None,:]*np.einsum('nkij,nij->nki',clock,vc)
    d=thermal[:,None,:]*np.einsum('nkij,ij->nki',heat,ah+vh)
    d+=speed[:,None,:]*np.einsum('nkij,nij->nki',clock,ac+vc)
    e[:,1:]+=np.cumsum(d[:,:-1],axis=1)
    e+=H[:,None,:]*(np.arange(heat.shape[1])+.5)[None,:,None]
    return e

def correct(y,m,tau,sig,row,xi,clock,eta,z0,geom,H,diag,sub):
    n,K=y.shape[:2]
    eps=tau/K
    both=row[:,6]>.5
    old=path(xi,clock,geom,row,H,m,eps)
    rhs=np.diff(y-old-sig[:,None,:]*eta,axis=1)
    _,U=chain(diag,sub,rhs,np.zeros((n,1,2),complex),np.zeros((n,2),complex),True)
    # Add the transpose of the first-difference map in the original
    # microstep innovations. A shared clock receives both tangential terms.
    ah,vh,ac,vc=geom
    thermal,speed=coeff(row,m,eps)
    xi=xi.copy()
    xi[:,:-1]+=(U[:,:,:,None].conj()*ah).real*thermal[:,None,:,None]
    xi[:,1:]+=(U[:,:,:,None].conj()*vh).real*thermal[:,None,:,None]
    push=np.zeros_like(clock)
    push[:,:-1]+=(U[:,:,:,None].conj()*ac[:,None]).real*speed[:,None,:,None]
    push[:,1:]+=(U[:,:,:,None].conj()*vc[:,None]).real*speed[:,None,:,None]
    push[both]=push[both].sum(2,keepdims=True)
    clock=clock+push
    signal=path(xi,clock,geom,row,H,m,eps)
    xnew=(y-signal).mean(1)+z0*(sig/np.sqrt(K))
    return xnew,xi,clock,signal

def proposal(data,y,m,theta,seed,tau,pool=16,paired=True,beta=None,details=False):
    n,K=y.shape[:2]
    if pool==1:paired=False
    sig=data[6]
    if not (n>0 and K>=2 and np.all(sig>0) and tau>0. and m in (1,2,3)):
        raise ValueError('Invalid physical inputs.')
    x0=(data[0]-1j*data[1])/np.sqrt(2.)
    if np.min(abs(x0)**2)<.45-1.e-11 or np.max(abs(x0)**2)>1.85+1.e-11:
        raise ValueError('Need the original annular initial prior.')
    t=np.asarray(np.broadcast_to(theta,(n,)),dtype=float).copy()
    rng=np.random.default_rng(seed)
    eps=tau/K
    x=model.position(y)
    geom=geometry(x,m)
    a,nodes=pool_data(data,m,pool,rng,paired)
    diag,sub=moments(geom,nodes,sig,eps,m)
    tendency,dir0=drift(x,a,m,t,eps)
    vals,_=chain(diag,sub,np.diff(y,axis=1),tendency,dir0)
    weights=softmax(vals[:,:,0],axis=1)
    post_mean=(vals[:,:,1]*weights).sum(1)
    true=vals[:,0,1]
    idx=(rng.random((n,1))>weights.cumsum(1)).sum(1).clip(max=pool-1)
    select=lambda u:u[np.arange(n),idx]
    selected=select(a)
    cand=select(vals)[:,1]
    xi=rng.standard_normal(data[7].shape)
    clk=rng.standard_normal(data[8].shape)
    both=selected[:,6]>.5
    clk[both,:,1]=clk[both,:,0]
    eta=rng.standard_normal(y.shape)+1j*rng.standard_normal(y.shape)
    z0=rng.standard_normal(x.shape)+1j*rng.standard_normal(x.shape)
    xp,xi,clk,signal=correct(y,m,tau,sig,selected,xi,clk,eta,z0,geom,select(tendency),
                    select(diag)[:,None,:,:],select(sub)[:,None,:,:])
    inside=((abs(xp)**2>=.45)&(abs(xp)**2<=1.85)).all(1)
    yp=_forward(xp,selected,xi,clk,m,tau,t,quadrature(m))
    old=path(data[7],data[8],geom,a[:,0,:],tendency[:,0,:],m,eps)
    def energy(v):
        return np.sum(abs(v/sig[:,None,:])**2,axis=(1,2))
    log_current=.5*(energy(y-old-x0[:,None,:])-(data[9]**2).sum((1,2,3)))
    log_proposed=.5*(energy(y-signal-xp[:,None,:])-energy(y-yp))
    ratio=log_proposed-log_current
    accept=inside*np.exp(np.minimum(0.,ratio))
    r=inside*expit(ratio)
    if beta is None:
        # Keep beta fixed under exchange of the true state and proposal.
        # This smooth default tends to one at fixed K*tau as K grows.
        c=abs(x)*np.array([[1.,m]])**2/sig
        beta=1./(1.+np.sqrt(K)*tau*np.linalg.norm(c,axis=1))
    elif np.ndim(beta)!=0 or not 0.<=beta<=1.:
        raise ValueError('Only a deterministic scalar beta in [0,1] is accepted.')
    naive=post_mean-true
    barker=r*(cand-true)
    extra=barker+(post_mean-cand)
    delta=barker+beta*extra
    metropolis=naive+(1.-accept)*(true-cand)
    if not np.isfinite(delta).all():raise ArithmeticError('Nonfinite MH correction.')
    out=dict(delta=delta,naive_delta=naive,accept=accept,outside=~inside,move=idx!=0,
          proposed=cand,frozen=true,pool_mean=post_mean,barker=barker,extra=extra,
          frozen_null=true+t*vals[:,0,2],frozen_curvature=vals[:,0,2],
          metropolis=metropolis,overlap=r,beta=np.broadcast_to(beta,(n,)),
          ess=1./np.sum(weights**2,axis=1),shared_prob=np.sum(nodes[:,:,3]*weights,axis=1))
    if details:out.update(idx=idx,candidates=a,nodes=nodes,weights=weights,values=vals,
        current_log_ratio=log_current,proposed_log_ratio=log_proposed,x=x,xp=xp,
        proposed_xi=xi,proposed_clock=clk,yp=yp,projected_current=old,projected_proposed=signal)
    return out

def labels(data,m,theta,seed,tau=.72,pool=16,paired=True,beta=None):
    """Independent prior draws at fixed or independently sampled theta.
    The auxiliary seed must be independent of the simulator and parameter.
    mh and origin are unbiased given Y,theta,sigma. naive is only diagnostic.
    """
    import origin_project as op
    y,base=op.labels(data,m,theta,tau)
    out=proposal(data,y,m,theta,seed,tau,pool,paired,beta)
    out.update(origin=base['origin'],mh=base['origin']+out['delta'],
               naive=base['origin']+out['naive_delta'])
    return y,out
