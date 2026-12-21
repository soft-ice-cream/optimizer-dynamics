"""The last eight features carry the second stream. Pre-gap inputs are identical."""
from data import *
from functools import lru_cache
@lru_cache(None)
def pooled():
    with np.load(WEIGHTS/'history_weights.npz') as f:return f['pooled']
def anchor(a,h,p):return baseline(a,h,p,pooled())[:,:a.shape[1]-N]
def design(a,h,p,b,extra=None):
    x=features(a,h,p,b)
    aux=np.zeros((len(a),a.shape[1],8),np.float32)
    if extra is not None:
        if extra.shape!=b.shape:raise ValueError('extra must contain only observations at gap times')
        g=a[:,N:]
        z=[extra,extra**2-1,extra*g,extra*b]
        for lag in (1,4,8,16):
            z.append(np.pad(extra,((0,0),(lag,0)))[:,:b.shape[1]])
        aux[:,N:]=np.stack(z,axis=2)
    return np.concatenate((x,aux),2)
def batch(d,i,mode):
    a,h,p=(d[k][i] for k in ('a','pre','pos'))
    b=anchor(a,h,p)
    if mode=='second':a=np.column_stack((a[:,:N],d['w'][i]))
    extra=d['w'][i] if mode=='two' else d['dup'][i] if mode=='repeat' else None
    return design(a,h,p,b,extra),b
RUNS=[(mode,seed) for seed in SEEDS for mode in ('two','one','repeat')]+[('second',273)]
PRIMARY='two273'
