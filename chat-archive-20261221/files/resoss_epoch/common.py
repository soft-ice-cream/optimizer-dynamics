"""Constant-momentum MLP training. Equal batch marginals, different temporal laws."""
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import csv,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
sys.path.insert(0,str(ROOT.parent/'resoss_function'))
import torch
import numpy as np
from probe import DEV,ten,loss,fwd,grad
from spectrum import build
B=16;HID=16;BETA=.9
BASE=(.06,.03,.003)
TASKS=('Digits','Wisconsin','Diabetes')
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def data(task,r,cols=('x','y','s')):
    with np.load(OUT/f'data_{task}_{r}.npz')as d:
        return [ten(d[j])for j in cols]
def batches(n,epochs,num,mode,seed):
    assert n%B==0
    rng=np.random.default_rng(seed)
    if mode=='rr':
        ix=rng.permuted(np.broadcast_to(np.arange(n,dtype=np.int32),(epochs*num,n)),axis=1)
    else:
        assert mode=='iid'
        ix=rng.integers(n,size=(epochs*num*n//B,B),dtype=np.int32)
        # Rejection is per row, so each batch is an independent ordered simple random sample.
        todo=np.arange(len(ix))
        while len(todo):
            u=np.sort(ix[todo],axis=1)
            todo=todo[(u[:,1:]==u[:,:-1]).any(1)]
            ix[todo]=rng.integers(n,size=(len(todo),B),dtype=np.int32)
    return ix.reshape(epochs,num,n//B,B).transpose(0,2,1,3).copy()
def unpack(w,d):
    return w[:,:d*HID].reshape(len(w),d,HID),w[:,d*HID:].reshape(len(w),HID+1,-1)
def step(task,x,y,w,v,lr):
    u,q=unpack(w,x.shape[-1])
    h,z=fwd(x,u,q)
    gu,gq=grad(task,x,y,u,q,h,z,1.)
    g=torch.cat([gu.flatten(1),gq.flatten(1)],1)
    v=BETA*v-lr*g
    return w+v,v
def evalset(task,x,y,w):
    u,q=unpack(w,x.shape[-1])
    _,z=fwd(x,u,q)
    zloss=loss(task,z,y)
    if task==0:p=z.softmax(-1); metric=(z.argmax(-1)==y.argmax(-1)).float().mean(1)
    elif task==1:p=z.sigmoid();metric=((z>0)==(y>.5)).float().mean((1,2))
    else:p=z;metric=(zloss*2).sqrt()
    return zloss,metric,p
def windows(K):
    j=np.arange(1,K+1,dtype=float)
    one=np.ones(K)
    D=2*np.eye(K)-np.diag(one[1:],1)-np.diag(one[1:],-1)
    def lagfree(Q):
        F=np.column_stack([one,K-j])
        U=np.linalg.solve(Q,F)
        w=U@np.linalg.solve(F.T@U,np.array([1.,0.]))
        assert abs(w@(K-j))<1e-9
        return w
    out=dict(mean=one,kay=j*(K+1-j),hann=np.sin(np.pi*j/(K+1))**2,ramp=j,
             iidlag=lagfree(np.eye(K)),rrlag=lagfree(D))
    return {k:v/v.sum()for k,v in out.items()}
def noise_seed(task,r,turn):
    return 721100000+task*1000000+r*100+turn
