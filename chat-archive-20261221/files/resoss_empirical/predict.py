"""Standalone causal predictors. No simulator, hidden labels, filter bank or Torch needed."""
from data import *
from functools import lru_cache
from scipy.special import expit
from time import perf_counter
NETS=[f'{name}{s}' for s in SEEDS for name in ('mse','tail')]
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

def linear_features(a,pos):
    t=a.shape[1]-N
    delayed=np.lib.stride_tricks.sliding_window_view(a,32,axis=1)[:,N-31:]
    return np.concatenate((delayed,delayed*pos[:,None,None]),2)

def fit_linear():
    # A single global 32-tap FIR correction. The coefficients may vary linearly with position.
    d=read('train')
    G=np.zeros((64,64));f=np.zeros(64)
    for j in range(BLOCK,len(d['a']),512):
        k=slice(j,j+512)
        a,p,r=d['a'][k],d['pos'][k],d['pre'][k]
        x=linear_features(a,p).reshape(-1,64)
        residual=d['y'][k]-baseline(a,r,p,history())
        G+=x.T@x
        f+=x.T@residual.ravel()
    w=np.linalg.solve(G+1.e-4*np.eye(64)*np.trace(G)/64,f)
    np.save(WEIGHTS/'fir.npy',w)
    return w

def measurements(a,pre,pos):
    a=np.asarray(a,float)
    pre=np.asarray(pre,float)
    if a.ndim!=2 or not len(a) or pre.shape!=(len(a),N) or not N<a.shape[1]<=N+H:
        raise ValueError('Expected auxiliary [B,96+t] and prefix [B,96], 1<=t<=96')
    pos=np.broadcast_to(np.asarray(pos,float),(len(a),))
    if not np.isfinite(a).all() or not np.isfinite(pre).all() or not ((0<=pos)&(pos<=1)).all():
        raise ValueError('Inputs must be finite, with position in [0,1].')
    return a,pre,pos

@lru_cache(None)
def scales():
    return json.loads((OUT/'scales.json').read_text(encoding='utf8'))

def reconstruct(a,pre,pos,method='tail273',policy='global'):
    a,pre,pos=measurements(a,pre,pos)
    if method not in NETS+['fir','history']+['square'+str(s) for s in SEEDS]:raise ValueError('unknown predictor')
    if policy not in ('full','global','group','noise_global','noise_group','original','both'):
        raise ValueError('unknown calibration')
    if method.startswith('square') and policy not in ('full','original','both'):
        raise ValueError('square requires a supplementary calibration')
    if method in ('fir','history') and policy in ('original','both'):
        raise ValueError('supplementary calibration for networks only')
    if policy.endswith('group') and not np.isin(pos,POS).all():
        raise ValueError('group calibration only defined for the six calibration positions')
    t=a.shape[1]-N
    values=[]
    for start in range(0,len(a),96):
        k=slice(start,start+96)
        z,p,s=a[k],pre[k],pos[k]
        b=baseline(z,p,s,history())[:,:t]
        if method=='history':values.append(b);continue
        if method=='fir':d=linear_features(z,s)@np.load(WEIGHTS/'fir.npy')
        else:d=run_net(features(z,p,s,b),weight(method))
        if policy=='full':gamma=1.
        elif policy in ('original','both'):
            gamma=json.loads((OUT/'severity_scales.json').read_text(encoding='utf8'))[method][policy]
        elif policy.endswith('global'):gamma=scales()[method][policy]
        else:gamma=np.asarray(scales()[method][policy])[np.searchsorted(POS,s),None]
        values.append(b+gamma*d.astype(float))
    return np.vstack(values)

def predict_all():
    w=fit_linear()
    for split in EVAL:
        sample=read(split)
        a,pre,pos,b=inputs(sample,history())
        result={'history':b}
        for n in ['fir']+NETS:result[n]=np.empty_like(b)
        start=perf_counter()
        for j in range(0,len(a),128):
            k=slice(j,j+128)
            x=features(a[k],pre[k],pos[k],b[k])
            result['fir'][k]=b[k]+linear_features(a[k],pos[k])@w
            for n in NETS:result[n][k]=b[k]+run_net(x,weight(n))
        np.savez(WORK/f'net_{split}.npz',**result)
        print(split,'inference seconds',round(perf_counter()-start,2),flush=True)

if __name__=='__main__':predict_all()
