"""Retrospective check only. Each predictor uses one 24-epoch training history.
Its target is the 16-epoch readout spread across the OTHER 63 paths from the
same original checkpoint. Stored four training modes, NOT full test Jensen G.
"""
from pathlib import Path
import numpy as np
from pool_window import save,weights
ARCHIVE=Path(__file__).resolve().parent.parent/'resoss_epoch'/'out'
K=16
N=24
U,W,_=weights(K)
def contrast(w):
    return np.array([w[:K-h]@w[h:]*(1 if h==0 else 2) for h in range(K)])
def project(x):
    # x: history x paths x measured coordinates. No pooling across paths.
    t=np.arange(len(x),dtype=float)
    A=np.column_stack((np.ones_like(t),t-t.mean()))
    remove=np.eye(len(x))-A@np.linalg.solve(A.T@A,A.T)
    e=np.einsum('ij,jrq->irq',remove,x)
    gamma=np.array([np.einsum('nrq,nrq->r',e[h:],e[:N-h])/N for h in range(K)])
    pred=contrast(W)@gamma-contrast(U)@gamma
    return gamma[1]/gamma[0],pred
def check():
    rows=[];summary=[]
    for task,name in enumerate(('Digits','Wisconsin','Diabetes')):
        for r in range(420,428):
            with np.load(ARCHIVE/f'branch_{task}_{r}.npz')as data:
                scores=data['rr_bar']*np.sqrt(data['l']/2.)
                assert scores.shape==(N+K,64,4)
            rho,pred=project(scores[:N])
            def variance_others(w):
                q=np.einsum('n,nrq->rq',w,scores[N:])
                q=q-q.mean(0)
                total=(q*q).sum()
                return (total-64/63*(q*q).sum(1))/62
            delta=variance_others(W)-variance_others(U)
            # Verify the exclusion and unbiased variance directly for one path.
            def brute(w):
                q=np.einsum('n,nrq->rq',w,scores[N:,1:])
                return q.var(0,ddof=1).sum()
            np.testing.assert_allclose(delta[0],brute(W)-brute(U),atol=1.e-16)
            row=dict(task=name,r=r,mean_lag1=rho.mean(),observed_kay_better=(delta<0).mean(),
                     always_uniform=(delta>=0).mean(),lag1_rule=((rho<0)==(delta<0)).mean(),
                     full_rule=((pred<0)==(delta<0)).mean(),predict_kay=(pred<0).mean())
            rows.append(row)
        local=[u for u in rows if u['task']==name]
        summary.append(dict(task=name,**{k:np.mean([a[k]for a in local])for k in row if k not in ('task','r')}))
    summary.append(dict(task='Overall',**{k:np.mean([a[k]for a in rows])for k in row if k not in ('task','r')}))
    save('pool_history',rows);save('pool_history_summary',summary)
    for r in summary:print(r['task'],{k:round(float(v),4)for k,v in r.items()if k!='task'})
if __name__=='__main__':check()
