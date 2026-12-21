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

def decide(z,w,offset):
    # At each checkpoint, either wait or commit to a nonzero scale.
    return hard(logits(z,w),offset)

def hard(y,offset):
    n=len(y)
    if not y.shape[1]:return np.full(n,H),np.zeros(n)
    split=y.shape[2]==2
    yes=(y[:,:,0] if split else (y[:,:,1:].max(2)-y[:,:,0]))>=offset
    ix=yes.argmax(axis=1)
    use=yes.any(1)
    if split:
        center=.07+.93/(1+np.exp(-y[np.arange(n),ix,1]))
        level=LEVELS[np.abs(center[:,None]-LEVELS).argmin(1)]
    else:
        level=LEVELS[y[np.arange(n),ix,1:].argmax(1)]
    return np.where(use,TIMES[ix],H),np.where(use,level,0.)

@lru_cache(None)
def config():
    return json.loads((OUT/'frozen.json').read_text(encoding='utf8'))

def action(a,h,p,b,u,name,z=None):
    if name in ('legacy','refit') or name.startswith('threshold'):
        threshold=config()[name].get('threshold',.6)
        hit=np.abs(u)>threshold
        return np.where(hit.any(1),hit.argmax(1),H),np.ones(len(a))
    row=config()[name]
    if z is None:z=decision_features(a,h,p,b,u)
    t,s=decide(z,weight(row['model']),row['offset'])
    if row.get('constant'):s=(s>0).astype(float)
    return t,np.minimum(s,row['cap'])/row['cap']

def rollout(b,u,start,amp):
    v=np.where(np.arange(u.shape[1])[None,:]>=start[:,None],u,0.)
    return limited(b,v)*amp[:,None]

@lru_cache(None)
def scales():
    return json.loads((OUT/'calibrated.json').read_text(encoding='utf8'))

def reconstruct(a,h,p,method='split273',calibrated=True,details=False):
    a,h,p=measurements(a,h,p)
    g=scales()[method]['gamma'] if calibrated else config()[method].get('cap',1.)
    pred=[];base=[];begin=[];amps=[]
    for i in range(0,len(a),128):
        k=slice(i,i+128)
        b,u=propose(a[k],h[k],p[k])
        idx,s=action(a[k],h[k],p[k],b,u,method)
        v=rollout(b,u,idx,s)
        base.append(b);pred.append(b+g*v)
        begin.append(np.where(g>0,idx,H));amps.append(np.where(idx<H,s*g,0.))
    if details:
        return dict(prediction=np.vstack(pred),baseline=np.vstack(base),
                    start=np.concatenate(begin),scale=np.concatenate(amps))
    return np.vstack(pred)
