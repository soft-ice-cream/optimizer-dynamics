"""Run the direct paired sign test and compute off-diagonal ROC on independent folds."""
from ends_models import *
POOL=[1024,16,4,512,16,1]
UNIT=8192
COST_FIELDS=('n','seconds','weight_mean','weight_max','target_sq','paired','seen','export')
def extract_scores(p,a,v,norm,B):
    stats=en.score(p,a,v,norm,True)
    raw=.5*(p-a-en.log2cosh(p)-en.log2cosh(a))+np.log(2.)
    if abs(stats['gain']*norm-raw.mean())>1.e-12:raise ArithmeticError
    u=p.reshape(-1,B).sum(1);w=a.reshape(-1,B).sum(1)
    gain=.5*(u-w-en.log2cosh(u)-en.log2cosh(w))+np.log(2.)
    d=dict(nats=raw.mean(),sd=raw.std(ddof=1),brier_prob=.25*(1.-norm*stats['brier']),
       check_brier_prob=.25*(1.-norm*stats['check_brier']),pool_gain=gain.mean(),
       pool_acc=.5+.25*(np.sign(u)-np.sign(w)).mean(),**stats)
    return d,raw
def verify(x,c):
    # Verify oddness of exported predictions without observing any teacher quantity.
    a=en.subset(x,slice(512))
    b=dict(a,odd=-a['odd'],mixed=-a['mixed'])
    return abs(predict(b,c)+predict(a,c)).max()
def evaluate(i,j,write=True):
    K,m,la=SETTINGS[i];s=seed(i,j,False)
    cfg=read_trial(i,j,False,'models')
    assert list(cfg['names'])==NAMES
    B=POOL[i//3]
    start=time.perf_counter()
    v=testset(UNIT,K,m,la,s)
    norm=(AMP*la)**2/K
    tdata=time.perf_counter()-start
    items=[];scores=[];costs=[];parity=[]
    for tag in NAMES:
        if tag in REF:
            p,a=[v['ref'+k]['expert'if tag=='direct'else tag]for k in ('p','a')]
            costs.append([0.]*len(COST_FIELDS))
        else:
            c=cfg[tag]
            p,a=[predict(v[k],c)for k in ('p','a')]
            parity.append(verify(v['p'],c))
            costs.append([float(c.get(k,c['n']if k=='seen'else 0.))for k in COST_FIELDS])
        d,z=extract_scores(p,a,v,norm,B)
        if not np.isfinite(list(d.values())).all()or not 0.<=d['auc']<=1.:raise ArithmeticError((i,j,tag))
        items.append(list(d.values()))
        scores.append(z)
    assert max(parity)<1.e-8
    out=dict(runseed=s,case=i,m=m,K=K,la=la,B=B,stat=np.array(items),metrics=np.array(list(d)),
       methods=np.array(NAMES),cov=np.cov(np.stack(scores)),n=UNIT,wall=time.perf_counter()-start,
       data=tdata,cost=np.array(costs),parity=np.array(parity))
    if write:dump(score_path(i,j),out)
    return out
def run(worker=0,total=1):
    for q,(i,j) in enumerate(CASES):
        if q%total!=worker or score_path(i,j).exists() or not model_path(i,j).exists():continue
        d=evaluate(i,j)
        print(q,i,j,round(d['wall'],3),float(d['parity'].max()),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
