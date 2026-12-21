"""Retrospective phase increment diagnostic on the old NSynth subset. No fitting."""
from pathlib import Path
import sys, json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'resoss_v3'/'real'))
from nsynth import load,HISTORY
def summary(split):
    u,ids,notes,count=load(split)
    n=HISTORY-1
    a,y=u[:,:,0],u[:,:,1]
    q=y*a.conj()**2
    level=abs(q[:,:HISTORY].mean(1))
    rows=[]
    for lag in (1,2,4,8):
        obs=(abs(q[:,n])>.5)&(abs(q[:,n+lag])>.5)
        for label,m in [('all',obs),('high',obs&(level>=.8)),('low',obs&(level<.8))]:
            if not m.any():continue
            group=np.unique(ids[m])
            fit=[]
            for ph in (y,q):
                z=(ph[:,n+lag]*ph[:,n].conj()).real
                fit.append(np.array([z[m&(ids==g)].mean() for g in group]))
            diff=fit[1]-fit[0]
            rows.append(dict(h=lag,label=label,valid=int(m.sum()),instruments=len(group),
                     own=float(fit[0].mean()),relative=float(fit[1].mean()),
                     improved=int((diff>0).sum()),contrast=float(diff.mean())))
    return dict(count=count,by_lag=rows)
if __name__=='__main__':
    r={k:summary(k) for k in ['train','test']}
    (ROOT/'retrospective.json').write_text(json.dumps(r,indent=2))
    for k,x in r.items():
        print(k,x['count'])
        for row in x['by_lag']:
            print(row['label'],row['h'],row['valid'],row['instruments'],*(round(row[z],3) for z in ['own','relative','contrast']))
