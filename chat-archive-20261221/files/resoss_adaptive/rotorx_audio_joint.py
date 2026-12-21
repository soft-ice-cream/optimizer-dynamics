"""Observed angular accelerations with a nuisance speed removed exactly.

A and B are integer coordinates on the observation torus. The first and
last columns of the latent covariance are not torus-valued and are never
estimated from test responses.
"""
from rotorx_audio_filter import *
from functools import lru_cache
from scipy.special import ndtr
# Eight process models at three measurement levels, with common motion
# uniformly spanning near-constant pitch, drift and substantial acceleration.
PROCESSES=((.0005,0.,0.),(.0005,.015,.01),(.05,0.,0.),(.05,.015,.01),
           (.75,0.,0.),(.75,.015,.01),(.05,.25,.01),(.75,.25,.01))
SCALES=(.0005,.008,.072)
DESIGNS=tuple((v,c,d,s)for v in SCALES for c,d,s in PROCESSES)
@lru_cache(None)
def maps(k,m,h):
    """Ordered rows b1, a2,b2, ..., a_{k-1},b_{k-1}, a_T,b_T."""
    if k<2 or int(h)!=h or h<1:raise ValueError
    n=k+1
    t=np.r_[np.arange(k,dtype=float),float(k-1+h)]
    z=np.eye(2*n)
    x=z[:n];y=z[n:]
    rows=[]
    for i in range(1,n):
        if i>=2:rows.append(x[i]-x[i-1]-(t[i]-t[i-1])*(x[i-1]-x[i-2]))
        rows.append((y[i]-y[i-1])-m*(x[i]-x[i-1]))
    M=np.stack(rows)
    # The torus chart is bijective and has unit volume.
    anchor=np.stack([x[0],x[1],y[0]])
    assert abs(abs(np.linalg.det(np.vstack([anchor,M])))-1.)<1.e-9
    assert np.allclose(M@np.r_[np.ones(n),np.zeros(n)],0.)
    assert np.allclose(M@np.r_[np.zeros(n),np.ones(n)],0.)
    assert np.allclose(M@np.r_[t,m*t],0.)
    return M,t
@lru_cache(None)
def process_terms(k,m,h,kind='brown'):
    M,t=maps(k,m,h)
    u,v=np.hsplit(M,2)
    B=np.minimum(t[:,None],t[None,:])
    if kind=='brown':K=B
    elif kind=='jitter':K=.5*np.eye(len(t))
    elif kind=='frozen':K=np.outer(t,t)/(k-1.)
    elif kind=='integrated':
        T=np.maximum(t[:,None],t[None,:])
        K=B**2*(3.*T-B)/(2.*(k-1.)**2)
    else:raise KeyError(kind)
    gx=u@K@u.T
    gy=m*m*v@K@v.T
    gc=m*(u@K@v.T+v@K@u.T)
    drift=v@np.outer(t,t)@v.T
    rel=v@B@v.T
    return np.stack([gx,gy,gc,rel,drift])
def covariance(k,m,h,sx,sy,q,d,s,c=1.,kind='brown',drives=None):
    if min(q,d,s)<0 or abs(c)>1.:raise ValueError
    M,t=maps(k,m,h)
    u=np.concatenate([sx,sy],axis=1)
    if u.shape!=(len(sx),M.shape[1])or np.min(u)<0:raise ValueError('sensor variance')
    base=np.einsum('i,ijk->jk',np.array([q,q,c*q,d,s]),process_terms(k,m,h,kind))
    C=base+(M*u[:,None,:])@M.T
    if drives is not None:
        # Independent Cartesian forcing contributes phase variance inversely
        # proportional to action in a local high-SNR angular approximation.
        ax,ay=drives
        if ax.shape!=sx.shape or ay.shape!=sy.shape:raise ValueError('drive shape')
        steps=np.diff(t)
        x=d*.1*(ax[:,1:]+ax[:,:-1])*steps
        y=d*.1*(ay[:,1:]+ay[:,:-1])*steps
        Mx,My=np.hsplit(M,2)
        A=np.column_stack([np.cumsum(U[:,::-1],axis=1)[:,:-1][:,::-1]for U in (Mx,My)])
        C+=(A*np.column_stack([x,y])[:,None,:])@A.T
        C-=d*process_terms(k,m,h,kind)[3]
    return C
def angular_data(history,ref,m,gaps=HORIZONS):
    x,y=history.transpose(2,0,1)
    if len(gaps)!=ref.shape[1]:raise ValueError('query')
    k=x.shape[1]
    if not np.all(abs(history)>0.):raise ValueError('incomplete history')
    a=np.angle(x);b=np.angle(y)
    z=np.column_stack([a,np.zeros(len(a)),b,np.zeros(len(b))])
    hist=wrap(z@maps(k,m,1)[0][:-2].T)
    dt=(a[:,-1]-a[:,-2])[:,None]
    query=wrap(np.angle(ref)-a[:,[-1]]-dt*np.asarray(gaps))
    carrier=unit(ref)**m*(unit(y[:,[-1]])*unit(x[:,[-1]]).conj()**m)
    def ratio(r,t):
        return np.clip((rms(r)[:,None]/np.maximum(abs(t),1.e-20))**2,.1,10.)
    return hist,query,carrier,ratio(x,x),ratio(y,y),ratio(x,ref),ratio(y,np.median(abs(y[:,-3:]),axis=1,keepdims=True))
def sensor(v,r):return np.clip(v*r,.000001,1.)
def history_factor(k,m,h,q,d,s,c,kind,v,sx,sy,tx,ty):
    a=np.column_stack([sensor(v,sx),sensor(v,tx)])
    b=np.column_stack([sensor(v,sy),sensor(v,ty)])
    drives=None
    if kind in ('action','uniform'):
        drives=(np.column_stack([sx,tx]),np.column_stack([sy,ty]))
        if kind=='uniform':drives=(np.ones_like(a),np.ones_like(b))
        kind='brown'
    C=covariance(k,m,h,a,b,q,d,s,c,kind,drives)
    return np.linalg.cholesky(C)
def update(raw,center,scale,logprob,ratio,width,turns):
    """Whiten one lifted observation with conditional standard deviation scale."""
    e=wrap(raw[:,None]-center)
    variance=scale**2
    u=e[:,:,None]+TAU*np.arange(-turns,turns+1)
    innovations=u/scale[:,None,None]
    scores=logprob[:,:,None]-.5*innovations**2
    scores=scores.reshape(len(u),-1)
    if width is not None:
        width=min(width,scores.shape[1])
        chosen=np.argpartition(-scores,width-1,axis=1)[:,:width]
        val=np.take_along_axis(scores,chosen,axis=1)
        np.put_along_axis(scores,chosen,-np.inf,axis=1)
        discarded=np.logaddexp.reduce(scores,axis=1)
    else:
        chosen=np.broadcast_to(np.arange(scores.shape[1]),scores.shape)
        val=scores
        discarded=-np.inf
    norm=logsumexp(val,axis=1)
    # ratio majorizes all missing posterior mass divided by retained mass.
    a=np.exp(-2.*np.pi**2/variance)
    top=np.log1p(2.*a/(1.-a))
    tail=np.log(2.)-.5*((2*turns+1)*np.pi)**2/variance
    tail-=np.log1p(-np.exp(-4.*(turns+1)*np.pi**2/variance))
    ratio=np.logaddexp(np.logaddexp(discarded,tail),ratio+top)-norm
    delta=np.take_along_axis(innovations.reshape(len(u),-1),chosen,axis=1)
    logp=val-norm[:,None]
    return chosen//u.shape[-1],delta,logp,ratio,norm-np.log(scale)-.5*np.log(TAU)
def branches(raw,L,width=8,turns=3):
    n,k=raw.shape
    ratio=np.full(n,-np.inf);logp=np.zeros((n,1));evidence=np.zeros(n)
    z=np.zeros((n,1,0))
    rows=np.arange(n)[:,None]
    for j in range(k):
        center=np.einsum('nij,nj->ni',z,L[:,j,:j])
        choice,step,logp,ratio,ev=update(raw[:,j],center,L[:,j,j],logp,ratio,width,turns)
        evidence+=ev
        z=np.concatenate([z[rows,choice],step[:,:,None]],axis=2)
    return z,logp,ratio,evidence
def finalize(b,query,carrier,L,turns=3,last=None):
    z,old,ratio,history=b
    center=np.einsum('nij,nj->ni',z,L[:,-2,:-2])
    choice,step,logp,bound0,ev=update(query,center,L[:,-2,-2],old,ratio,last,turns)
    a=np.einsum('nij,nj->ni',z,L[:,-1,:-2])
    angle=np.take_along_axis(a,choice,axis=1)+step*L[:,-1,-2,None]
    scale=carrier*np.exp(-.5*L[:,-1,-1]**2)
    pred=scale*np.sum(np.exp(logp)*char(angle),axis=1)
    limit=2.*abs(scale)*expit(bound0)
    return pred,limit,history+ev
def principal(raw,carrier,L):
    direct=np.linalg.solve(L[:,:-1,:-1],raw[:,:,None])[:,:,0]
    z=np.sum(direct*L[:,-1,:-1],axis=1)
    return carrier*np.exp(-.5*L[:,-1,-1]**2)*char(z)
def performance(C):
    """Dominance certificate over all relative-only rules in the model."""
    d=C.shape[-1]
    b=np.arange(0,d-2,2)
    cross=C[:,-1,b]
    B=C[:,b][:,:,b]
    vB=C[:,-1,-1]-np.sum(cross*np.linalg.solve(B,cross[:,:,None])[:,:,0],axis=1)
    L=np.linalg.cholesky(C)
    vAB=L[:,-1,-1]**2
    scales=np.sqrt(np.diagonal(C[:,:-1,:-1],axis1=1,axis2=2))
    tail=np.minimum(1.,2.*np.sum(ndtr(-np.pi/scales),axis=1))
    excess=np.exp(-vAB)*(-np.expm1(vAB-vB)-4.*tail)
    return vB,vAB,tail,excess
def solve(data,m,design,kind='brown',c=1.,width=8,turns=3,gaps=HORIZONS,last=None,diagnostics=False):
    hist,query,carrier,sx,sy,tx,ty=data
    v,q,d,s=design;k=sx.shape[1]
    out=[];err=[];ev=[];direct=[]
    for j,h in enumerate(gaps):
        L=history_factor(k,m,h,q,d,s,c,kind,v,sx,sy,tx[:,j],ty[:,0])
        if j==0:
            pref=L[:,:-2,:-2]
            b=branches(hist,pref,width,turns)
        elif diagnostics:
            assert np.max(abs(pref-L[:,:-2,:-2]))<1.e-9
        y,e,w=finalize(b,query[:,j],carrier[:,j],L,turns,last)
        out.append(y);err.append(e);ev.append(w)
        if diagnostics:direct.append(principal(np.column_stack([hist,query[:,j]]),carrier[:,j],L))
    info=dict(value=np.column_stack(out),error=np.column_stack(err),logp=np.column_stack(ev))
    if diagnostics:info['principal']=np.column_stack(direct)
    if not all(np.isfinite(v).all()for v in info.values()):raise ArithmeticError
    return info
