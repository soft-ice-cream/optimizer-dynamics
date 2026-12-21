"""Summarize the stability, endpoint and matched-step experiments."""
import numpy as np
import pandas as pd
from pathlib import Path
OUT=Path(__file__).resolve().parent/'out'
def save(s,n):
    s.to_csv(OUT/(n+'.csv'),index=False)
def main():
    b,r=[pd.concat([pd.read_csv(OUT/f'{prefix}_{j}.csv')for j in range(36)],ignore_index=True) for prefix in ('b','r')]
    assert len(b)==108 and len(r)==36*(23*7+9)
    b['alpha']=b.full/(1-b.beta)
    assert (np.diff(b.pivot(index='j',columns='beta',values='alpha').to_numpy(),axis=1)>0).all()
    b['puretrace']=2*16*(1-b.beta)/b.tr
    for name in ['det','single','energy','trace','puretrace','bound','near','random','eta']:
        b[name+'_ratio']=b[name]/b.full
    save(b,'boundary')
    p=b[b.beta==.9]
    print('full residual',b.res.max(),'partial',p[['near_res','random_res']].max().max())
    print('eta exceeds threshold',sum(p.eta>p.full))
    print('median threshold ratios to full')
    m=p.groupby('task')[[k for k in p if k.endswith('_ratio')]].median()
    print(m.round(5).to_string())
    save(m.reset_index(),'median')
    for name in ('near','random'):
        print(name,((p[name]/p.full-1)/p.gap).groupby(p.task).mean().to_dict())
    print('near beating random',(p.near<p.random).sum())
    matched=r[r.method=='matched'].copy()
    matched['unsafe']=matched.ratio>=1
    save(matched.groupby(['task','scale','beta'])[['mean','median','ratio','double','unsafe','capped']].mean().reset_index(),'matched')
    z=r[r.method!='matched']
    print('capped candidates',z.capped.sum())
    hold=[]
    for (task,name),rows in z.groupby(['task','method']):
        for split in range(4):
            cand=rows.loc[rows.split!=split].groupby('scale')['mean'].mean()
            opt=cand.idxmin()
            target=rows[(rows.split==split)&(rows.scale==opt)]
            assert len(target)==3
            hold.append(target)
    ho=pd.concat(hold,ignore_index=True)
    assert ho.capped.sum()==0 and len(ho)==36*7
    save(ho,'selected')
    print('step scaling via leave-one-split-out')
    for key,tag in [(['task','method'],'scores'),(['task','phase','method'],'scores_stage')]:
        t=ho.groupby(key)[['mean','median','ratio','double']].mean().reset_index()
        save(t,tag)
        print(t.pivot(index=key[:-1],columns='method',values='mean').round(5).to_string())
    print(ho.groupby(['task','method']).scale.unique().to_string())
    print('matched cases',matched.capped.sum())
if __name__=='__main__':main()
