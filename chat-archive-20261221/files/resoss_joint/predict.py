"""Standalone causal predictors. No simulator, hidden labels, filter bank or Torch needed."""
from data import *
from functools import lru_cache
from scipy.special import expit
from time import perf_counter
NETS=[f'{name}{s}' for s in SEEDS for name in ('mse','tail','square','joint')]
@lru_cache(None)
def weight(name):
    with np.load(WEIGHTS/f'{name}.npz') as f:return dict(f)
@lru_cache(None)
def history():
    return np.load(WEIGHTS/'history.npy')

def run_net(x,w):
    u=x@w['rnn.weight_ih_l0'].T+w['rnn.bias_ih_l0']
    h=np.zeros((len(x),64),np.float32)
    out=np.empty((len(x),x.shape[1]-N,64),np.float32)
    for t in range(x.shape[1]):
        v=h@w['rnn.weight_hh_l0'].T+w['rnn.bias_hh_l0']
        g=expit(u[:,t,:128]+v[:,:128])
        n=np.tanh(u[:,t,128:]+g[:,:64]*v[:,128:])
        h=n+g[:,64:]*(h-n)
        if t>=N:out[:,t-N]=h
    z=out@w['head.0.weight'].T+w['head.0.bias']
    return ((z*expit(z))@w['head.2.weight'].T+w['head.2.bias'])[:,:,0]

def measurements(a,pre,pos):
    a=np.asarray(a,float)
    pre=np.asarray(pre,float)
    if a.ndim!=2 or not len(a) or pre.shape!=(len(a),N) or not N<a.shape[1]<=N+H:
        raise ValueError('Expected auxiliary [B,96+t] and prefix [B,96], 1<=t<=96')
    pos=np.broadcast_to(np.asarray(pos,float),(len(a),))
    if not np.isfinite(a).all() or not np.isfinite(pre).all() or not ((0<=pos)&(pos<=1)).all():
        raise ValueError('Inputs must be finite, with position in [0,1].')
    return a,pre,pos


LABELS=['mse','tail','square','joint']
def raw(a,pre,pos,names):
    b=baseline(a,pre,pos,history())[:,:a.shape[1]-N]
    x=features(a,pre,pos,b)
    u=np.stack([run_net(x,weight(n)) for n in names],axis=1).astype(float)
    return b,u

def limited(b,u):
    # Enforce sum u²<=.25H and sum [(b+u)²-b²]_+<=.40H causally.
    d=np.empty_like(u)
    left=np.full(len(u),.25*H)
    budget=np.full(len(u),.4*H)
    for j in range(u.shape[1]):
        v=b[:,j]
        cap=np.sqrt(np.maximum(0.,left))
        rad=np.sqrt(np.maximum(budget,0.)+v*v)
        q=np.clip(u[:,j],np.maximum(-cap,-rad-v),np.minimum(cap,rad-v))
        d[:,j]=q
        left-=q*q
        budget-=np.maximum(0.,q*(2*v+q))
    return d

def reconstruct(a,pre,pos,name='joint273',policy='both'):
    a,pre,pos=measurements(a,pre,pos)
    states=json.loads((OUT/'scales.json').read_text(encoding='utf8'))
    if name=='certified':
        gamma=json.loads((OUT/'certificate.json').read_text(encoding='utf8'))['gamma']
        names=['joint273']
    elif name in NETS or name in ['blend'+str(s) for s in SEEDS]:
        gamma=states[name][policy]
        if name in NETS:names=[name]
        else:
            names=[m+name[5:] for m in LABELS]
            w=np.array(json.loads((OUT/'blends.json').read_text(encoding='utf8'))[name])
    else:raise ValueError('unknown network')
    preds=[]
    for i in range(0,len(a),128):
        sl=slice(i,i+128)
        b,u=raw(a[sl],pre[sl],pos[sl],names)
        d=u[:,0] if len(names)==1 else np.einsum('bmt,m->bt',u,w)
        if name=='certified':d=limited(b,d)
        preds.append(b+gamma*d)
    return np.vstack(preds)

def run():
    for split in ['val','cal','altcal','test','shift']:
        d=read(split)
        a,pre,pos=d['a'],d['pre'],d['pos']
        base=np.empty((len(a),H))
        values=np.empty((len(a),len(NETS),H),np.float32)
        for j in range(0,len(a),128):
            k=slice(j,j+128)
            base[k],values[k]=raw(a[k],pre[k],pos[k],NETS)
        np.savez(WORK/f'nets_{split}.npz',b=base,d=values)
        print(split,base.shape,flush=True)
if __name__=='__main__':run()
