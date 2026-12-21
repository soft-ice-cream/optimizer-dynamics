"""Make disjoint, deterministic splits; no fitted transform sees validation or test data."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'resoss_function'))
from train import source,setup
import numpy as np
from sklearn.model_selection import train_test_split
OUT=ROOT/'out'
OUT.mkdir(exist_ok=True)
B=16
def split(task,r):
    x,y=source(task)
    seed=95100000+10000*task+7*r
    cls=task!=2
    nt=int(.6*len(x))//B*B
    a,b=train_test_split(np.arange(len(x)),train_size=nt,stratify=y if cls else None,random_state=seed)
    v,t=train_test_split(b,test_size=.5,stratify=y[b]if cls else None,random_state=seed+1)
    assert np.array_equal(np.sort(np.r_[a,v,t]),np.arange(len(x)))
    x=x/16. if task==0 else (x-x[a].mean(0))/np.maximum(x[a].std(0),1e-12)
    if task==0:y=np.eye(10)[y]
    elif task==1:y=y[:,None].astype(float)
    else:y=((y-y[a].mean())/y[a].std())[:,None]
    x=np.c_[x,np.ones(len(x))]
    states=[]
    for j in range(3):
        u,w=setup(x,y,np.random.default_rng(61000000+100000*task+101*r+j))
        states.append(np.r_[u.ravel(),w.ravel()])
    return dict(x=x[a],y=y[a],xv=x[v],yv=y[v],xt=x[t],yt=y[t],s=np.asarray(states),tr=a,va=v,te=t)
if __name__=='__main__':
    for task in range(3):
        for r in [*range(420,428),*range(500,520)]:
            d=split(task,r)
            np.savez(OUT/f'data_{task}_{r}.npz',**d)
        print(task,[d[x].shape for x in ['x','xv','xt','s']])
