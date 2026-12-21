"""Locked real-vs-synthetic graph protocol. All training sources are paired."""
from replay_store import *
from replay_conditional import clock
import hashlib
CONF=[(12,False),(36,False),(72,False),(36,True)]
R=16
NTR=1024
NTEST=2048
MODES=['wave','cubic','phase','mean','prior','real']
CASES=[(u,i)for u in range(R)for i in range(len(CONF))]
CACHE=CACHE/'locked'
MODELS=ROOT/'replay_models'
SCORES=ROOT/'replay_scores'
def base(u,i):
    if (u,i)not in CASES:raise ValueError('Invalid index')
    return 1710000000+500000*u+50000*i
def folder(u,i):
    return CACHE/('%02d_%d'%(u,i))
def training(y,A,mode,seed):
    if mode in ('cubic','phase'):return replay(y,A,mode=mode,wave=True)
    if mode not in ('wave','mean','prior'):raise ValueError('Use observations only')
    da=clock(y,.06,seed,sample=mode!='mean',prior=mode=='prior')
    return replay(y,A,mode='known',clock=da,wave=True)
def write(path,key,A,y):
    i,j=np.triu_indices(A.shape[1],1)
    x,g=pack(y)
    if not np.isfinite(x).all() or not np.isfinite(g).all():raise ArithmeticError('Feature extraction')
    np.savez(path/(key+'.npz'),x=x,g=g,target=A[:,i,j].astype(np.float32))
def one(u,i):
    k,stress=CONF[i]
    seed=base(u,i)
    root=folder(u,i);root.mkdir(exist_ok=True,parents=True)
    def test(n,offset,key):
        d=split(NTEST,n,k,seed+offset,stress,False)
        write(root,key,d['A'],d['real'])
    test(5,10000,'test')
    if i==1:test(10,30000,'test10')
    tr=split(NTR,5,k,seed,stress,True)
    A=tr['A']
    rows=[]
    gap=np.linalg.norm(tr['real']-tr['free'])
    for mode in MODES:
        z=tr['real'] if mode=='real' else training(tr['free'],A,mode,seed+5000)
        rows.append(dict(mode=mode,error=float(np.linalg.norm(z-tr['real'])/gap)))
        write(root,mode,A,z)
    (root/'complete.json').write_text(json.dumps(dict(seed=seed,rows=rows)),encoding='utf8')
def run(worker=0,total=1):
    assert 0<=worker<total
    for j,(u,i)in enumerate(CASES):
        if j%total!=worker or (folder(u,i)/'complete.json').exists():continue
        t=time.perf_counter()
        one(u,i)
        print(u,i,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
