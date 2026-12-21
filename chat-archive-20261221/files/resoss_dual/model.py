"""Causal inference. The secondary signal is ONE input (either w or a repeated sensor)."""
from inputs import *
from predict import raw,run_net,weight,limited,measurements
from legacy_features import decision_features,logits,TIMES
NETS={m+str(s):m for m,s in RUNS}
OLD=('legacy','oldgate','tuned','retuned')
def legacy_times(a,h,p,b,u):
    z=decision_features(a,h,p,b,u)
    if not z.shape[1]:return np.full(len(a),H)
    score=4*(z[:,:,23]-np.log(11.))+logits(z,weight('v273'))[:,:,0]
    yes=score>=2.
    return np.where(yes.any(1),TIMES[yes.argmax(1)],H)
def threshold_times(u,t):
    use=np.abs(u)>t
    return np.where(use.any(1),use.argmax(1),H)
def direction(b,u,t,gain):
    return limited(b,np.where(np.arange(b.shape[1])>=t[:,None],gain*u,0.))
@lru_cache(None)
def settings():return json.loads((OUT/'frozen.json').read_text())
@lru_cache(None)
def scales():return json.loads((OUT/'scales.json').read_text())
def estimate(a,pre,pos,extra=None,method=PRIMARY,details=False):
    """For second273 supply original a history & w gap as a, without an extra channel."""
    a,h,p=measurements(a,pre,pos)
    need=method=='difference' or NETS.get(method) in ('two','repeat')
    if need:
        extra=np.asarray(extra,float)
        if extra.shape!=(len(p),a.shape[1]-N) or not np.all(np.isfinite(extra)):
            raise ValueError('Need one additional channel, shape [B,t], gap only')
    elif extra is not None:raise ValueError('This method takes just one gap sensor')
    c=settings()[method];g=scales()[method]
    out=[]
    for j in range(0,len(p),128):
        ix=slice(j,j+128)
        aa,hh,pp=a[ix],h[ix],p[ix]
        b=anchor(aa,hh,pp)
        if method in OLD:
            b0,x=raw(aa,hh,pp,['wide273']);u=x[:,0]
            if method=='legacy':b=b0
        elif method=='difference':u=(extra[ix]-.6*aa[:,N:])/.8-b
        else:u=run_net(design(aa,hh,pp,b,extra[ix] if need else None),weight(method)).astype(float)
        t=legacy_times(aa,hh,pp,b0,u) if method in ('legacy','oldgate') else threshold_times(u,c['threshold'])
        d=direction(b,u,t,c['gain'])
        out.append(dict(pred=b+g*d,base=b,start=np.where(g>0,t,H),raw=u,direction=d))
    pack={k:np.concatenate([f[k] for f in out]) for k in out[0]}
    return pack if details else pack['pred']
