"""Phase memories made from past observations, with no targets in the query function."""
import os
for s in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[s]='1'
import numpy as np

LENGTH=12
HYP=10
GRID=(1,2,4,8)
def unit(z):
    r=abs(z)
    return z/np.where(r==0.,1.,r)
def pair(z):
    return np.stack((z.real,z.imag),-1)
def norm_amp(z):
    return np.sqrt((abs(z)**2).mean(1,keepdims=True)).clip(1.e-15)
def relative_amp(z,n):
    return np.log(np.maximum(abs(z)/n,.005)).clip(-4,3)
def fit_phase(p,l):
    # Locally constant angular drift. Rotate before fitting to avoid the +/-pi branch cut.
    s=p[:,-l:]
    inc=s[:,1:]*s[:,:-1].conj()
    d=inc.mean(1)
    slope=np.angle(d)
    j=np.arange(1-l,1,dtype=float)
    t=j-j.mean()
    for _ in range(2):
        q=s*np.exp(-1j*slope[:,None]*j)
        v=np.angle(q*q.mean(1,keepdims=True).conj())
        slope=slope+(v*t).sum(1)/(t*t).sum()
    q=s*np.exp(-1j*slope[:,None]*j)
    intercept=q.mean(1)
    return slope,intercept,d
def oscillator(p,hs):
    # p is either the original phasor or the relative phasor. Same procedure for both.
    h=hs[None,:]
    n=len(p)
    last=p[:,-1]
    phase=[p[:,-l:].mean(1) for l in (1,3,LENGTH)]
    slope=[np.zeros(n) for _ in phase]
    quality=[]
    for l in (2,4,LENGTH):
        w,b,d=fit_phase(p,l)
        phase.append(last)
        slope.append(np.angle(d))
        if l>2:
            phase.extend([last,b])
            slope.extend([w,w])
        res=p[:,-l:].mean(1)*last.conj()
        aln=b*last.conj()
        vel=np.exp(1j*w)
        q=[res.real,res.imag,abs(res),d.real,d.imag,abs(d)]
        if l>2:
            q.extend([aln.real,aln.imag,abs(aln),vel.real,vel.imag,
                      np.angle(vel*d.conj())])
        quality+=q
    phi=np.stack(phase,1)
    w=np.stack(slope,1)
    assert phi.shape[1]==HYP
    z=phi[:,None]*np.exp(1j*w[:,None]*h[:,:,None])
    q=np.stack(quality,1)
    return z,q,phi,w
def encode(past,reference,gaps=GRID,k=2,phase_only=False,wrong=False):
    """past [n,12,2], observed reference [n,len(gaps)]. All entries are complex.
    The query time is relative to past[:, -1]. No missing-band values enter here.
    """
    past=np.asarray(past,np.complex128);f=np.asarray(reference,np.complex128)
    hs=np.asarray(gaps,float)
    if (past.ndim!=3 or past.shape[1:]!=(LENGTH,2) or f.shape!=(len(past),len(hs))
        or hs.ndim!=1 or np.any(hs<1) or not np.all(hs==np.floor(hs)) or
        not np.all(np.isfinite(past)) or not np.all(np.isfinite(f))):
        raise ValueError('Need complex histories [B,12,2], visible queries [B,Q] and positive frame lags')
    if not isinstance(k,(int,np.integer)) or k<1:raise ValueError(k)
    if wrong:k=1
    if phase_only:past=unit(past);f=unit(f)
    x,y=past.transpose(2,0,1)
    a,v,b=unit(x),unit(y),unit(f)
    nx,ny=norm_amp(x),norm_amp(y)
    ax,ay,af=relative_amp(x,nx),relative_amp(y,ny),relative_amp(f,nx)
    ratio=np.log(nx/ny).clip(-4,4)
    q=v*a.conj()**k
    z0,g0,m0,w0=oscillator(v,hs)
    zk,gk,mk,wk=oscillator(q,hs)
    za,ga,ma,wa=oscillator(a,hs)
    # Forecast X = a**k from the unmultiplied carrier's angular velocity.
    zx=za**k
    # Local signal quality and constant drift diagnostics, all from history.
    energy=[]
    for e in (ax,ay):
        energy.extend([e[:,-1],e[:,-3:].mean(1),e.std(1),e[:,-4:].std(1),
            abs(np.diff(e,axis=1)).mean(1),np.min(e,axis=1)])
    env=np.column_stack([*energy,ratio])
    hist=np.column_stack((g0,gk,ga,env))
    carrier=b**k
    preds=np.concatenate([z0,zk*carrier[:,:,None]],axis=2)
    # Complex frames are expressed relative to the latest observed nonzero unit phasor.
    def rel(u):
        last_idx=LENGTH-1-np.argmax(abs(u[:,::-1])>.5,axis=1)
        return u[np.arange(len(u)),last_idx]
    a0=rel(a)
    v0=rel(v)
    rx=a*a0.conj()[:,None]
    ry=v*v0.conj()[:,None]
    rf=b*a0.conj()[:,None]
    rq=ry*rx.conj()**k
    rfc=rf**k
    def step(p):
        return np.column_stack([np.zeros(len(p)),p[:,1:]*p[:,:-1].conj()])
    raw=np.concatenate([pair(rx),pair(ry),pair(step(a)),pair(step(v)),
                        ax[:,:,None],ay[:,:,None],np.broadcast_to(ratio[:,None],(*a.shape,1))],axis=2)
    aligned=np.concatenate([raw,pair(rq),pair(step(q))],axis=2)
    hh=np.broadcast_to(hs[None,:],f.shape)
    time=np.stack([hh/8,np.log2(hh)/3,np.sqrt(hh/8)],-1)
    query=np.concatenate([pair(rf),af[:,:,None],time],2)
    aligned_query=np.concatenate([query,pair(rfc)],axis=2)
    # Endpoint diagnostics are the residuals of the reference's own predictions.
    xi=b[:,:,None]*za[:,:,[0,4,8]].conj()
    evidence=np.concatenate([af[:,:,None],pair(xi).reshape(*f.shape,-1),
                     pair(xi**k).reshape(*f.shape,-1)],axis=2)
    out=dict(cand=pair(preds),hist=hist,time=time,evidence=evidence,
             raw=raw,aligned=aligned,query=query,aligned_query=aligned_query,
             v0=pair(v0),rfk=pair(rfc),h=hh,env=env,
             slope=np.stack([w0,wk,wa],1),intercept=pair(np.stack([m0,mk,ma],1)),
             future=pair(b),xobs=pair(carrier),mom_cand=pair(np.stack((z0,zx,zk),axis=2)))
    return {key:np.ascontiguousarray(val,dtype=np.float32) for key,val in out.items()}
def input_arrays(data,gaps=GRID):
    # Separate all allowed inputs from the validation targets by construction.
    z=data['z'];i=LENGTH-1+np.asarray(gaps)
    return z[:,:LENGTH].copy(),z[:,i,0].copy()
def target(data,gaps=GRID):
    return pair(unit(data['z'][:,LENGTH-1+np.asarray(gaps),1].astype(np.complex128))).astype('f')
def weights(ids,notes):
    # Same weight for each instrument, then each note, then each eligible history start.
    size=len(ids)
    un,first,rev,counts=np.unique(notes,return_index=True,return_inverse=True,return_counts=True)
    ui,idx,ns=np.unique(ids[first],return_inverse=True,return_counts=True)
    assert np.all(ids[first][rev]==ids)
    return (size/(len(ui)*ns[idx][rev]*counts[rev])).astype('f')
def complex_of(z):
    return z[...,0]+1j*z[...,1]
