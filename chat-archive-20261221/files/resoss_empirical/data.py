"""Shared utilities. Training code opens complete noisy records only."""
from pathlib import Path
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import numpy as np
import csv,json
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'
OUT=ROOT/'results'
WEIGHTS=ROOT/'weights'
for path in (OUT,WEIGHTS):path.mkdir(exist_ok=True)
N=H=96
BLOCK=8192
TOL=.02
SEEDS=(273,419,991)
POS=np.array([0.,.03,.1,.25,.5,1.])
EVAL=('cal','groupcal','test','shift')

def read(split):
    with np.load(WORK/f'{split}.npz') as f:return dict(f)

def write(name,rows):
    with (OUT/f'{name}.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def base_input(a,pre,pos):
    return np.column_stack([a[:,:N],pre,pos])

def baseline(a,pre,pos,w):
    return base_input(a,pre,pos)@w

def fit_base():
    train,val=read('train'),read('val')
    x=base_input(train['a'],train['pre'],train['pos'])[:BLOCK]
    y=train['y'][:BLOCK]
    xv=base_input(val['a'],val['pre'],val['pos'])
    g=x.T@x
    h=x.T@y
    trials=[]
    for lam in (1.,10.,100.,500.,2000.,5000.):
        w=np.linalg.solve(g+lam*np.eye(g.shape[0]),h)
        err=((xv@w-val['y'])**2).mean()
        trials.append((err,lam,w))
    err,lam,w=min(trials,key=lambda t:t[0])
    print('ridge history',err,lam,flush=True)
    np.save(WEIGHTS/'history.npy',w)
    write('history_fit',[dict(lambda_ridge=l,val_mse=e,chosen=l==lam) for e,l,_ in trials])
    return w

def inputs(d,w):
    # The entire prefix of the missing channel is available. No measured gap targets.
    return d['a'],d['pre'],d['pos'],baseline(d['a'],d['pre'],d['pos'],w)

def features(a,pre,pos,b):
    # Historical channels, current open-loop reference, lagged observations and causal products.
    t=a.shape[1]-N
    s=np.column_stack([pre,b[:,:t]])
    q=np.arange(-N,t)
    flag=np.broadcast_to((q>=0).astype(float),a.shape)
    time=np.broadcast_to(np.maximum(q+1,0)/H,a.shape)
    p=np.broadcast_to(pos[:,None],a.shape)
    data=[a,s,flag,time,p,a*s,a*a-1.,s*s-1.]
    for lag in (4,8,16,24):
        l=np.pad(a[:,:-lag],((0,0),(lag,0)))
        r=np.pad(s[:,:-lag],((0,0),(lag,0)))
        data.extend([l,r,l*s,r*a])
    return np.stack(data,axis=2,dtype=np.float32)
