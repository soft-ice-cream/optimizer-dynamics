"""One-pass blinded evaluation and quadrature/parity audits on the new folds."""
from twogain_fit import *
from duo_net import metrics
from duo_challenger_base import pick
from duo_shared import prepare
def score(m,u):
    t0=time.perf_counter()
    te=data(m,u,False);tr=data(m,u)
    params=load(model_path(m,u))
    assert int(params['seed'])==seed(m,u)+5000 and list(params['key'])==NAMES
    t=te['theta']
    estimates=[];cost=[];diag=[];aud=[]
    for (field,limit),names in GROUPS.items():
        x=prepare(variant(te,field)['y'],limit)
        mods={k:params.get(k)for k in names}
        for k in names:
            if mods[k]is None:assert k in ('analytic','unlimited','original','bridge','bridge24')
        scale=np.maximum(AMP*abs(x['s']).max((1,2)),AMP**2*np.linalg.eigvalsh(x['h']).max((1,2)))
        ranks=np.argsort(scale)
        which=np.unique(np.r_[np.arange(64),ranks[-32:]])
        front=pick(x,which)
        ts=t[which]
        # High-mode sign flip reverses odd scores and both gains.
        neg={k:(-v if k in ('s','odd','band_s')else v)for k,v in front.items()}
        start=time.perf_counter()
        pred=net2.evaluate(x,t,mods)
        seconds=time.perf_counter()-start
        dense=net2.evaluate(front,ts,mods,True)
        rev=net2.evaluate(neg,-ts,mods)
        for k,cfg in mods.items():
            p=pred[k]
            d=metrics(p,t)
            err=np.max(abs(dense[k]-p[which]),0)
            q=rev[k]
            opposite=np.column_stack([q[:,0],-q[:,1:3],1.-q[:,3]])
            parity=np.max(abs(opposite-p[which]))
            if not np.isfinite(p).all()or max(parity,err.max())>1.e-5:
                raise ArithmeticError((m,u,k,parity,err))
            if cfg is None:sec=0.;ns=0;seen=0;diff=0.;M2=0.;B=0.
            else:
                ns=int(cfg['n']);seen=int(cfg.get('unique',ns))
                z=tr['label_'+str(cfg['key'])][:ns]
                assert len(z)==ns
                M2=np.mean(np.sum(z*z,axis=1))
                B=np.max(abs(z))
                sec=cfg.get('seconds',sum(float(cfg.get(a,0.))for a in ('setup','fit','fine_setup','fine_time')))
                diff=cfg.get('export',cfg.get('fine_gradient',0.))
            cost.append([ns,seen,sec,diff,M2,B,seconds,len(names)])
            estimates.append(list(d.values()))
            diag.append([*err,parity,scale.max(),len(which)])
            aud.append(p[:,0])
    cov=np.cov(np.stack(aud))
    result=dict(m=m,u=u,total=time.perf_counter()-t0,seed=seed(m,u),names=np.array(NAMES),
             metrics=np.array(list(d)),stat=np.array(estimates),diag=np.array(diag),
             cost=np.asarray(cost,float),cov=cov,order=tr['precision'].max(0))
    dump(score_path(m,u),result)
    return result['total']
def run(worker=0,total=1):
    for j,(m,u)in enumerate(CASES):
        if j%total!=worker or score_path(m,u).exists()or not model_path(m,u).exists():continue
        print(j,m,u,round(score(m,u),2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
