"""CPU inference for partial-band phase prediction. No labels required."""
from functools import lru_cache
from statistics import median
from time import perf_counter
import json
import numpy as np
from track import filter_all,initialize,GRID,weights,unit,nb
from data import N,OUT,WORK,load,generate,REGIMES

@lru_cache(maxsize=10)
def parameters(band,seed):
    with np.load(OUT/f'cpu_{band}_{seed}.npz') as f: return dict(f)

def linear(x,ck,k):
    return np.einsum('ni,ki->nk',x,ck[f'{k}_weight'])+ck[f'{k}_bias']

def predict(x,h,band=2,seed=161,method='neural'):
    """x [batch, >=512+max(h)] noisy prefix then visible-only real signal.
    h [batch] in {16,64,128}. band 2 hides the upper harmonic, 1 the lower.
    Output: complex posterior phasor estimates at the last requested sample.
    """
    x=np.ascontiguousarray(x,dtype='f')
    h=np.asarray(h)
    if (band not in (1,2) or x.ndim!=2 or len(x)==0 or h.shape!=(len(x),)
       or not np.isin(h,[16,64,128]).all() or x.shape[1]<N+h.max()):
        raise ValueError('Invalid band, length or horizon')
    h=h.astype('int64')
    ck=parameters(band,seed)
    init=initialize(x)
    if method=='single':
        z=filter_all(x,h,init,band,0,.00015,.6)
        return np.exp(1j*z[:,0]-.5*z[:,1])
    snap=np.empty((len(GRID),len(x),2))
    raw=np.stack([filter_all(x,h,init,band,0,s,r,snap[i]) for i,(s,r) in enumerate(GRID)])
    a,v,_,ll,V=raw.transpose(2,0,1)
    P=np.exp(1j*a-.5*v)
    W=weights(ll,float(ck['temp']))
    if method=='bank': return (W*P).sum(0)
    if method!='neural': raise ValueError('method must be neural, bank or single')
    B=(P[::3]*weights(ll[::3],1.)).sum(0)
    A=P*unit(B).conj()[None,:]
    prior,hist=snap.transpose(2,0,1)
    X=np.vstack([h/128,abs(B),A.real,A.imag,W,weights(hist-prior,1),weights(ll-hist,1),np.log1p(V)])
    inp=(X.T.astype('f')-ck['mu'])/ck['sd']
    z=linear(inp,ck,0)
    scores=linear(z/(1+np.exp(-z)),ck,2)
    g=weights(scores.T,1.)[:12]
    return B+ck['scale']*((P*g).sum(0)-B)

def verify():
    worst=0.
    for b in (2,1):
        with np.load(WORK/f'probe_{b}_fresh.npz') as f:
            expected=f['safe_augmented']
        for i,mode in enumerate(REGIMES):
            d=generate(mode,b,'test',offset=36000)
            x=d['x'][:36]
            h=d['h'][:36]
            x[np.arange(x.shape[1])>=N+h[:,None]]=np.nan
            for j,seed in enumerate([161,271,389,491,593]):
                out=predict(x,h,b,seed)
                err=np.max(abs(out-expected[i*len(d['x']):i*len(d['x'])+len(x),j]))
                assert err<2.e-5,err
                worst=max(worst,err)
    return worst

def benchmark():
    err=verify()
    d=load(2,'test')
    ids=np.arange(256)*31
    x,h=(d[k][ids] for k in ('x','h'))
    times={}
    for nt in [2,8]:
        nb.set_num_threads(min(nt,nb.config.NUMBA_NUM_THREADS))
        for m in ['single','bank','neural']:
            for _ in range(5):predict(x,h,method=m)
            t=[]
            for _ in range(11):
                start=perf_counter()
                for j in range(5): predict(x,h,method=m)
                t.append((perf_counter()-start)*200)
            times[m+str(nt)]=median(t)
    record=dict(worst_abs_error=err,batch=256,ms=times)
    print(record)
    (OUT/'cpu_ms.json').write_text(json.dumps(record,indent=2))

if __name__=='__main__': benchmark()
