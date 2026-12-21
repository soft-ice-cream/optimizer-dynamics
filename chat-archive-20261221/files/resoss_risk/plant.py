"""Exact linear SDE, causal scalar Kalman plans and paired simulated observations."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
import numpy as np
from pathlib import Path
from itertools import product
from scipy.linalg import expm,solve_continuous_lyapunov
from functools import lru_cache
from scipy.special import expit
import numba as nb
nb.set_num_threads(min(8,nb.config.NUMBA_NUM_THREADS))
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
N=H=96
POS=[0.,.03,.10,.25,.5,1.]
CUTS=(0,32,64,96)
PAR=list(product((.92,1.,1.08),(.92,1.,1.08),(.65,.90),(1.,1.5)))
STD=(1.,1.,.90,1.)
# 0 = switch immediately. 96 = no switch during observation.
GRID=[(theta,t) for theta in PAR for t in CUTS]
G=len(GRID)
OLD=np.array([j for j,(q,t) in enumerate(GRID) if q[2:]==STD[2:] and t in (0,96)],np.int64)
NEG=GRID.index((STD,0));PLUS=GRID.index((STD,96))
SEED=1906174

def scenarios(name):
    if name=='exact':
        return [(q,CUTS,SEED+j) for j,q in enumerate(PAR)]
    assert name in ('continuous','mirror')
    rng=np.random.default_rng(SEED+4927)
    return [(tuple(rng.uniform([.92,.92,.65,.8],[1.08,1.08,.95,1.5])),
        (0,int(rng.integers(1,48)),int(rng.integers(48,96)),96),SEED+10912+j) for j in range(24)]

@lru_cache(None)
def model(q,sign):
    f1,f2,rho,ns=q
    w=2*np.pi*np.array([1.15*f1,1.61*f2]);zeta=np.array([.045,.065])
    A=np.block([[np.zeros((2,2)),np.eye(2)],[-np.diag(w*w),-np.diag(2*zeta*w)]])
    D=np.zeros((4,4))
    g=np.sqrt(4*zeta*w**3)
    D[2:,2:]=np.outer(g,g)*np.array([[1,sign*rho],[sign*rho,1]])
    P=solve_continuous_lyapunov(A,-D)
    F=expm(A/32)
    Q=P-F@P@F.T
    return F,(Q+Q.T)/2,(P+P.T)/2,.18*ns,.12*ns

def simulate(q,cuts,seed,n=48):
    rng=np.random.default_rng(seed)
    F,Q,P,sa,sr=model(q,1)
    common=rng.standard_normal((n,N+H,4))
    perm=[0,2,1,3]
    chol=lambda m:np.linalg.cholesky(m[np.ix_(perm,perm)])[perm]
    W=chol(Q)
    Wm=chol(model(q,-1)[1])
    assert np.allclose(Wm[::2],W[::2])
    Wm[::2]=W[::2]
    pos=common@W.T
    neg=common@Wm.T
    x=np.empty((4,n,N+H,4))
    x[:,:,0]=common[:,0]@chol(P).T
    for t in range(1,N+H):
        x[:,:,t]=x[:,:,t-1]@F.T+np.where((t>=N+np.array(cuts))[:,None,None],neg[:,t],pos[:,t])
    assert np.all(x[:,:,:N]==x[:1,:,:N]) and np.all(x[:,:,:,0]==x[:1,:,:,0])
    ea=rng.normal(0,sa,(n,N+H))
    er=rng.normal(0,sr,(n,N))
    r=x[:,:,:,1].reshape(-1,N+H)
    # r is never passed to the estimator beyond the observed prefix.
    a=(x[:,:,:,0]+ea).reshape(-1,N+H)
    y=(x[:,:,:N,1]+er).reshape(-1,N)
    return a,r,y

def observations(raw,pos,mirror=False):
    a,r,y=raw
    aux=a+pos*r
    if mirror:aux[:,N:]=a[:,N:]-pos*r[:,N:]
    return np.ascontiguousarray(aux),np.ascontiguousarray(y),r[:,N:].copy()

def plans(pos,models,post=None):
    """Observation update plans using precomputed gains. No measurements required."""
    if post is None:post=pos
    F,Q,P,sa,sr=[np.array(a) for a in zip(*(model(q,1) for q,t in models))]
    flip=np.array([model(q,-1)[1] for q,t in models])
    cut=np.array([t for q,t in models])
    # One transition then auxiliary update, followed by target update before gap.
    shape=(len(models),2*N+H)
    K=np.empty((*shape,4))
    V=np.empty(shape)
    for t in range(N+H):
        if t:
            P=F@P@F.transpose(0,2,1)+np.where((t<N+cut)[:,None,None],Q,flip)
        for j in range(2 if t<N else 1):
            i=2*t+j if t<N else N+t
            h=np.array([1.,pos if t<N else post,0.,0.]) if j==0 else np.array([0.,1.,0.,0.])
            c=P@h
            v=c@h+(sa if j==0 else sr)**2
            V[:,i]=1/v
            K[:,i]=c/v[:,None]
            P=P-K[:,i,:,None]*c[:,None,:]
            P=(P+P.transpose(0,2,1))/2
    assert np.isfinite(K).all() and V.min()>0
    return F[:,[0,1,2,3,0,1,2,3],[0,1,0,1,2,3,2,3]].copy(),K,V,np.log(V)

def bank(pos):
    # Append two reference filters with uncorrelated future excitation and no updates.
    # Use sign-zero Q after gap without changing the correlated prefix.
    F,K,V,L=plans(pos,GRID)
    f,Q,P,sa,sr=model(STD,1)
    h=np.array([1.,pos,0.,0.])
    q0=model(STD,0)[1]
    K0=K[PLUS].copy()
    for t in range(N+H):
        if t:P=f@P@f.T+(Q if t<N else q0)
        for j in range(2 if t<N else 1):
            obs=h if not j else np.array([0,1.,0.,0.])
            c=P@obs
            gain=c/(c@obs+(sa if not j else sr)**2)
            if t>=N:K0[t+N]=gain
            P=P-np.outer(gain,c)
    Kb=K0.copy()
    Kb[2*N:]=0
    ix=np.r_[np.arange(G),PLUS,PLUS]
    return F[ix],np.concatenate((K,K0[None],Kb[None])),V[ix],L[ix]

@nb.njit(cache=True,parallel=True)
def track(aux,pre,pos,post,F,K,V,L):
    batch=aux.shape[0]
    count=F.shape[0]
    # Each column is a complete, pre-specified hypothesis.
    out=np.empty((batch,count,H))
    ll=np.empty((batch,count,H+1))
    for z in nb.prange(batch*count):
        i=z//count; c=z%count
        a,b,va,vb,w=0.,0.,0.,0.,0.
        f=F[c]
        for t in range(N+H):
            if t>0:
                a,va=f[0]*a+f[4]*va,f[2]*a+f[6]*va
                b,vb=f[1]*b+f[5]*vb,f[3]*b+f[7]*vb
            for j in range(2 if t<N else 1):
                k=2*t+j if t<N else N+t
                e=pre[i,t]-b if j else aux[i,t]-a-(pos if t<N else post)*b
                w+=.5*(L[c,k]-e*e*V[c,k])
                a+=K[c,k,0]*e
                b+=K[c,k,1]*e
                va+=K[c,k,2]*e
                vb+=K[c,k,3]*e
            if t>=N-1:
                ll[i,c,t-N+1]=w
                if t>=N:out[i,c,t-N]=b
    return out,ll

def reference(aux,pre,pos,post,theta,cuts):
    # Independent vector KF conditioned on correct dynamics, position and path.
    n=len(aux)//4
    F,Q,P0,sa,sr=model(theta,1)
    qneg=model(theta,-1)[1]
    C=np.array([[1.,pos,0.,0.],[0.,1.,0.,0.]])
    V=np.diag([sa**2,sr**2])
    x=np.zeros((n,4));P=P0.copy()
    for j in range(N):
        if j:
            P=F@P@F.T+Q
            x=x@F.T
        gain=np.linalg.solve(C@P@C.T+V,C@P).T
        P=P-gain@C@P
        x+=(np.column_stack([aux[:n,j],pre[:n,j]])-x@C.T)@gain.T
    y=np.empty((4*n,H));h=np.array([1.,post,0.,0.])
    for j,cut in enumerate(cuts):
        m=x.copy();r=P.copy()
        sl=slice(n*j,n*(j+1))
        for t in range(H):
            m=m@F.T
            r=F@r@F.T+(Q if t<cut else qneg)
            w=r@h
            gain=w/(h@w+sa**2)
            m+=(aux[sl,t+N]-m@h)[:,None]*gain
            r-=np.outer(gain,w)
            y[sl,t]=m[:,1]
    return y
