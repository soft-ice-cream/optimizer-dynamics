"""Independent experiments: a pool of free records for training, and graph tests.
Labels in every non-privileged branch come from a new random graph, never a real one.
The privileged training branch uses the same draw of hidden variables for comparison.
"""
from common import *
from replay import simulate,replay
from replay_features import pack
CACHE=ROOT/'replay_cache'
DEV=[(5,12,False),(5,36,False),(5,72,False),(10,36,False),(5,36,True)]
def condition(i,dev=True):
    if dev:
        N,K,stress=DEV[i]
        return dict(n=768,m=2048,N=N,K=K,stress=stress,seed=1704000000+100000*i,
                    modes=['real','constant','frequency','chirp','cubic','phase','filter','shuffled','known'])
    raise KeyError(i)
def split(size,N,K,seed,stress,paired):
    out=[]
    for j in range(0,size,128):
        out.append(simulate(min(size-j,128),N,K,seed+10*(j//128),stress=stress,paired=paired))
    return {k:np.concatenate([z[k] for z in out],axis=0) for k in out[0]}
def prefix(i,dev=True):
    return ('dev' if dev else 'study')+'_%03d'%i
def store(i,dev=True):
    cfg=condition(i,dev)
    n,m,N,K,stress,seed,modes=cfg.values()
    savepath=CACHE/prefix(i,dev)
    savepath.mkdir(exist_ok=True,parents=True)
    edge=np.triu_indices(N,1)
    test=split(m,N,K,seed+10000,stress,False)
    x,g=pack(test['real'])
    target=test['A'][:,edge[0],edge[1]].astype(np.float32)
    np.savez(savepath/'test.npz',x=x,g=g,target=target)
    del test,x,g,target
    tr=split(n,N,K,seed,stress,True)
    target=tr['A'][:,edge[0],edge[1]].astype(np.float32)
    for mode in modes:
        if mode=='real':
            val=tr['real']
        elif mode=='known':
            val=replay(tr['free'],tr['A'],mode=mode,clock=tr['clock'],gamma=tr['gamma'])
        else:
            val=replay(tr['free'],tr['A'],mode=mode)
        x,g=pack(val)
        np.savez(savepath/(mode+'.npz'),x=x,g=g,target=target)
    (savepath/'complete.json').write_text(json.dumps(cfg),encoding='utf8')
    print(i,seed,n,K,N,flush=True)
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    for i in range(len(DEV)):
        store(i)
