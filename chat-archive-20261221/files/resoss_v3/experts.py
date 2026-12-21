"""Independent records for a small neural combiner and a risk-control probe."""
from data import WORK,OUT,REGIMES,SIZES,generate,load
from track import candidates,initialize,weights,unit,TEMPS
import numpy as np
import json

def read(band,split):
    if split=='val': return load(band,'val')
    pieces=[generate(mode,band,'test',offset={'train':17000,'fresh':36000,'stress':51000}[split],
                     stress=split=='stress') for mode in REGIMES]
    return {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}

def make(band):
    temp=json.loads((OUT/f'choice_{band}.json').read_text())['EKF']['temp']
    for split in ('val','train','fresh','stress'):
        d=read(band,split)
        start=initialize(d['x'])
        def run(h): return candidates({**d,'h':h},band,0,start)
        h=d['h']
        P,_,ll,V=run(h)
        hist=run(h*0)[2]
        prior=run(h*0-96)[2]
        W=weights(ll,temp)
        M=(W*P).sum(0)
        pp=P[::3]
        if split=='val':
            err=[np.mean(abs((pp*weights(ll[::3],v)).sum(0)-d['y'])**2) for v in TEMPS]
            base_temp=TEMPS[np.argmin(err)]
        B=(pp*weights(ll[::3],base_temp)).sum(0)
        A=P*unit(B).conj()[None,:]
        X=np.vstack([h/128,abs(B),A.real,A.imag])
        Y=np.vstack([X,W,weights(hist-prior,1),weights(ll-hist,1),np.log1p(V)])
        info={k:d[k] for k in ('h','linked','y','broken')}
        np.savez(WORK/f'expert_{band}_{split}.npz',B=B,M=M,P=P.T,X=X.T.copy(),Y=Y.T.copy(),
                 base_temp=base_temp,**info)
        print(band,split,base_temp,X.shape,Y.shape,flush=True)

if __name__=='__main__':
    for b in (1,2): make(b)
