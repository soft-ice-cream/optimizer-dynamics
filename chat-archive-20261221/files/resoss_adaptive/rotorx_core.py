"""Shared observed inputs and audit utilities. No raw data or network access."""
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import csv,sys,time,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
ORIG=ROOT.parent/'resoss_slow'
SRC=ORIG/'data'
OUT=ROOT/'results'
OUT.mkdir(parents=True,exist_ok=True)
CACHE=OUT/'rotorx_cache'
WEIGHT=OUT/'rotorx_weights'
SAVE=OUT/'rotorx_scores'
H=12
HORIZONS=(1,2,4,8)
I=np.arange(H)
T=H-1+np.asarray(HORIZONS)
def unit(z):
    return z/np.where(abs(z)>0,abs(z),1.)
def bound(z):
    return z/np.maximum(1.,abs(z))
def angle(x):
    return np.angle(np.exp(1j*x))
def char(x):
    return np.exp(1j*x)
def rms(x,axis=1):
    return np.sqrt(np.mean(abs(x)**2,axis))
def data(name,labels=False):
    if not name.isalnum() or name[-1]not in ('2','3','4'):raise ValueError(name)
    with np.load(SRC/(name+'.npz'),allow_pickle=False)as archive:
        d=dict(archive)
    z=d.pop('z').astype(np.complex128)
    if not (z.shape==(len(d['ids']),20,2)and np.isfinite(z).all()):raise ValueError('Unexpected data')
    d.update(m=int(name[-1]),hist=z[:,:H].copy(),ref=z[:,T,0].copy())
    if labels:d.update(target=unit(z[:,T,1]))
    return d
def weights(ids,notes):
    unique,first,number,size=np.unique(notes,return_index=True,return_inverse=True,return_counts=True)
    k,idx,n=np.unique(ids[first],return_inverse=True,return_counts=True)
    assert np.all(ids[first][number]==ids)
    w=1./(len(k)*n[idx][number]*size[number])
    if not np.isclose(w.sum(),1.):raise ArithmeticError('Weights')
    return w
def risk(d,z):
    err=(abs(z-d['target'])**2).mean(1)
    return float(np.dot(weights(d['ids'],d['note']),err))
def write(name,rows):
    with (OUT/('rotorx_'+name+'.csv')).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def read(name):
    with (OUT/('rotorx_'+name+'.csv')).open(encoding='utf8')as stream:return list(csv.DictReader(stream))
def parts(n,b=384):
    for j in range(0,n,b):yield slice(j,min(j+b,n))
def mixed(rows):
    return {k:np.concatenate([r[k]for r in rows],0)for k in rows[0]}
def archive(file,values,dense=False):
    file.parent.mkdir(exist_ok=True,parents=True)
    temp=file.with_suffix('.tmp.npz')
    (np.savez_compressed if dense else np.savez)(temp,**values)
    temp.replace(file)
def load(file):
    with np.load(file,allow_pickle=False)as f:return dict(f)
def md5(file):
    with file.open('rb')as f:return hashlib.file_digest(f,'md5').hexdigest()
def check():
    train=data('fit2',True);dev=data('dev2',True)
    assert not set(train['ids'])&set(dev['ids'])and not set(train['note'])&set(dev['note'])
    rows=[]
    for name in ('fit2','dev2','sol2','sol3','sol4','rotor2','rotor3','rotor4','electronic2','synthetic2'):
        d=data(name,True)
        n=len(d['ids']);q=np.unique(d['note']).size
        nt=np.unique(d['ids']).size
        w=weights(d['ids'],d['note'])
        if name.startswith('rotor'):
            assert (n,q,nt)==(4800,1200,24)
            assert np.all(np.sort(d['sensor'].reshape(-1,4),axis=1)==np.arange(4))
            assert np.all(d['source'].reshape(-1,4)==d['source'][::4,None])
            assert np.all(d['note'].reshape(-1,4)==d['note'][::4,None])
            assert len(np.unique(d['source']))==1200
            assert np.allclose(w,1/n)
            if name=='rotor2':template=d
            for key in ('note','start','frequency','sensor','condition','ids','source','ref'):
                assert np.array_equal(d[key],template[key])
            assert np.array_equal(d['hist'][:,:,0],template['hist'][:,:,0])
        if not name.startswith(('fit','dev')):
            obs=load(ORIG/'results'/'scores'/(name+'_main.npz'))
            for key in ('note','ids','start'):assert np.array_equal(d[key],obs[key]),(name,key)
            expected=abs(unit(d['hist'][:,[-1],1])-d['target'])**2
            assert np.max(abs(obs['loss_hold']-expected))<4.e-7
        rows.append(dict(dataset=name,rows=n,notes=q,ids=nt,all_history_nonzero=int(np.sum((abs(d['hist'])>0.).all((1,2)))),
                    silent_ref=int((d['ref']==0).sum()),silent_y=int((d['target']==0).sum()),
                    md5=md5(SRC/(name+'.npz'))))
    write('lineage',rows)
    print('Input layouts and archived risks match.')
if __name__=='__main__':check()
