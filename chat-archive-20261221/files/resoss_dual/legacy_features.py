"""Causal decision and inference. No hidden response, regime or true dynamics needed."""
from predict import raw,limited,measurements,weight
from data import *
from scipy.special import softmax
from functools import lru_cache
TIMES=np.arange(3,92,4,dtype=int)
LEVELS=np.array([.07,.15,.28,.45,.70,1.])
BASE_THRESH=np.round(np.arange(.20,.851,.05),3)
WIDE='wide273'

def propose(a,h,p):
    b,u=raw(a,h,p,[WIDE])
    return b,u[:,0]

def decision_features(a,h,p,b,u):
    """Features at t depend on samples <=t. No future statistic or outcome."""
    n,t=u.shape
    j=TIMES[TIMES<t]
    if not len(j):return np.empty((n,0,24),'f')
    aux=a[:,N:]
    v=np.abs(u)
    def rolling(z,width):
        z=np.pad(np.cumsum(z,axis=1),((0,0),(1,0)))
        k=j+1
        return (z[:,k]-z[:,np.maximum(k-width,0)])/np.minimum(k,width)[None,:]
    def const(w):return np.broadcast_to(w,(n,len(j)))
    def rms(v):return np.sqrt((v*v).mean(1))[:,None]
    pre_a=a[:,:N]
    denom=np.maximum(1e-6,rms(h)*rms(pre_a))
    history_corr=(pre_a*h).mean(1)[:,None]/denom
    strength=np.maximum.accumulate(v,axis=1)[:,j]
    avg=np.cumsum(v,axis=1)[:,j]/(j+1)
    items=[const((j+1)/H),const(p[:,None]),v[:,j],strength,avg,
           rolling(v,4),rolling(v,12),rolling(v,24),np.sqrt(rolling(u*u,12)),
           np.abs(b[:,j]),np.abs(aux[:,j]),np.sqrt(rolling(b*b,12)),
           np.sqrt(rolling(aux*aux,16)),rolling(b*u,12),rolling(u*aux,12),
           rolling(aux*b,16),const(rms(h)),const(rms(pre_a)),const(history_corr),
           const(rms(np.diff(h,axis=1))),const(rms(np.diff(pre_a,axis=1))),
           np.abs(u[:,j]-u[:,j-3]),np.abs(aux[:,j]-aux[:,j-3]),
           np.log1p(25*strength)]
    return np.stack(items,axis=-1).astype(np.float32)

def logits(z,w):
    x=np.clip((z-w['mean'])/w['sd'],-5.,5.)
    for i in (0,2,4):
        x=x@w[f'{i}.weight'].T+w[f'{i}.bias']
        if i!=4:x=np.tanh(x)
    return x

