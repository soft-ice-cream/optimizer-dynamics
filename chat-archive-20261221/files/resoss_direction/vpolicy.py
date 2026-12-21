"""Second independent study. Train with the scale used at deployment and choose pre-budget gain."""
from policy import *
GAINS=np.array([.7,1.,1.5,2.,3.])
MAXIMUM=.32
SCALES=np.array([.08,.16,.24,MAXIMUM])
@lru_cache(None)
def vcfg():return json.loads((OUT/'vfrozen.json').read_text())
@lru_cache(None)
def vscales():return json.loads((OUT/'vcalibrated.json').read_text())
def choose_v(z,w,off):
    if not z.shape[1]:return np.full(len(z),H),np.zeros(len(z)),np.ones(len(z))
    y=logits(z,w)
    return decode(y,z,off)
def decode(y,z,off):
    # A multiplicative correction to a gate based on running peak GRU evidence.
    score=4.*(z[:,:,23]-np.log(1+25*.4))+y[:,:,0]
    yes=score>=off
    idx=yes.argmax(1)
    use=yes.any(1)
    r=y[np.arange(len(z)),idx]
    k=GAINS[r[:,1:1+len(GAINS)].argmax(1)]
    s=SCALES[r[:,1+len(GAINS):].argmax(1)]
    return np.where(use,TIMES[idx],H),np.where(use,s/MAXIMUM,0.),k
def va(a,h,p,b,u,m,z=None):
    cfg=vcfg()[m]
    if 'threshold' in cfg:
        hit=np.abs(u)>cfg['threshold']
        start=np.where(hit.any(1),hit.argmax(1),H)
        return start,np.ones(len(a)),np.full(len(a),cfg['gain'])
    if z is None:z=decision_features(a,h,p,b,u)
    if cfg['model']=='split273':
        t,s=decide(z,weight('split273'),config()['split273']['offset'])
        c=config()['split273']['cap']
        return t,np.minimum(s,c)/c,np.ones(len(t))
    t,s,k=choose_v(z,weight(cfg['model']),cfg['offset'])
    if cfg.get('constant'):s=(s>0).astype(float)
    if cfg.get('unit'):k=np.ones(len(t))
    return t,s,k
def update(a,h,p,method='v273',calibrated=True,details=False):
    a,h,p=measurements(a,h,p)
    g=vscales()[method]['gamma'] if calibrated else vcfg()[method]['cap']
    start=[];scale=[];gain=[];base=[];pred=[]
    for j in range(0,len(p),128):
        r=slice(j,j+128)
        b,u=propose(a[r],h[r],p[r])
        t,s,k=va(a[r],h[r],p[r],b,u,method)
        y=b+g*rollout(b,u*k[:,None],t,s)
        start.append(np.where(g>0,t,H));scale.append(np.where(t<H,g*s,0.))
        gain.append(k);base.append(b);pred.append(y)
    if details:return dict(start=np.concatenate(start),scale=np.concatenate(scale),
        gain=np.concatenate(gain),baseline=np.vstack(base),prediction=np.vstack(pred))
    return np.vstack(pred)
