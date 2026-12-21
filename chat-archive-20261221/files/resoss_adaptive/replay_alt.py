"""Second development set: resample hidden clock errors, including within-window covariance."""
from replay_store import *
from replay_conditional import predict
MODES=['real','condition','mean','wave','partial','prior','empirical','filter']
def prepare_alt(i):
    N,K,stress=DEV[i]
    n,m,seed=768,2048,1705200000+50000*i
    cfg=dict(n=n,m=m,N=N,K=K,stress=stress,seed=seed,modes=MODES)
    path=CACHE/prefix(20+i)
    path.mkdir(exist_ok=True,parents=True)
    edge=np.triu_indices(N,1)
    for paired,b,s in [(False,m,seed+10000),(True,n,seed)]:
        tr=split(b,N,K,s,stress,paired)
        target=tr['A'][:,edge[0],edge[1]].astype(np.float32)
        for mode in MODES if paired else ['test']:
            val=tr['real'] if mode in ('real','test') else predict(tr['free'],tr['A'],mode,s+5000)
            x,g=pack(val)
            np.savez(path/(mode+'.npz'),x=x,g=g,target=target)
    (path/'complete.json').write_text(json.dumps(cfg),encoding='utf8')
    print(i,N,K,seed,flush=True)
def correct_reference(test):
    import graphnet as gn
    # Directed local log odds and pairwise corrections before message passing.
    x,g,_=test
    loc=x[...,0]+x[...,1]-.5*(x[...,2]+x[...,3])+.275*x[...,4]
    coupling=g.sum(-1)
    idx=gn._edge_idx(x.shape[1])
    return np.concatenate([gn.star_logits(loc[j:j+64],coupling[j:j+64],rounds=8)[:,idx[0],idx[1]].numpy()
                            for j in range(0,len(x),64)]).astype(float)
def fit_alt():
    import replay_learn as rl
    rows=[]
    for i in (1,2,3,4,0):
        out=rl.run(i+20,conf=dict(kind='vector',width=24,steps=240,lr=.003,drop=.25))
        test=rl.loadpath(CACHE/prefix(i+20)/'test.npz')
        ref=rl.metrics(test[-1].numpy(),correct_reference(test))
        out.append(dict(out[0],method='bp',**ref))
        print(i,[(r['method'],round(float(r['loss']),6),round(float(r['auc']),6))for r in out],flush=True)
        rows.extend(out)
        save('replay_alt_dev',rows)
if __name__=='__main__':
    if len(sys.argv)>1:fit_alt()
    else:
        for i in (1,2,3,4,0):prepare_alt(i)
