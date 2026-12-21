"""Conditional paired analysis across independent split/initialization seeds."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest
OUT=Path(__file__).resolve().parent/'out'
METHODS=['det','add','drive','energy','indep','full']
def write(t,name):
    t.to_csv(OUT/(name+'.csv'),index=False)
def main():
    raw=[];by=[];contrasts=[]
    for path in sorted(OUT.glob('pred_*.npz')):
        key=path.stem[5:]
        task,r,phase=map(int,key.split('_'))
        label=dict(task=task,r=r,phase=phase)
        with np.load(path)as p,np.load(OUT/f'choice_{key}.npz')as v,np.load(OUT/f'run_{key}.npz')as e:
            train0,test0=e['base']
            loss=e['obs'].mean(-1)
            off=e['off'].mean(-1)
            pred=p['values']+train0
            assert np.array_equal(v['predpick'],p['pick'])
            for i in range(10):
                raw.append(dict(**label,arm=i//5,idx=i%5,eta=p['eta'][i],ratio=e['actions'][i,1],rms=p['rms'][i],
                    **dict(zip(METHODS,pred[i])),base=train0,on=loss[0,0,i],test=loss[0,1,i],
                    off=off[0,i]if i<5 else np.nan,toff=off[1,i]if i<5 else np.nan))
            for arm in [0,1]:
                picks={n:5*arm+j for n,j in zip(METHODS,p['pick'][arm])}
                picks.update(fixed=5*arm+2,unit=5*arm+4)
                if not arm:picks.update(valid=int(v['pickv']),wide=10,scalar=11)
                i=picks['full']
                for name,j in picks.items():
                    # Comparisons below are positive if the full rule has lower loss.
                    by.append(dict(**label,arm=arm,method=name,idx=j,eta=e['actions'][j,0],ratio=e['actions'][j,1],
                        train=loss[0,0,j],test=loss[0,1,j],later=loss[1,1,j],initial=test0,
                        off=off[1,j]if j<5 else np.nan))
                    if name=='full' or j>9:continue
                    a=loss[0,1,j]-loss[0,1,i]
                    b=loss[0,0,j]-loss[0,0,i]
                    gain=(pred[j,5]-pred[i,5])
                    contrasts.append(dict(**label,arm=arm,other=name,full=i%5,alt=j%5,change=int(i!=j),
                       gain=a,rel=a/loss[0,1,j],train=b,local=gain,scaled=gain/train0,
                       rel32=(loss[1,1,j]-loss[1,1,i])/loss[1,1,j],
                       offgain=off[1,j]-off[1,i]if not arm else np.nan,
                       delta=(a-(off[1,j]-off[1,i]))if not arm else np.nan,
                       feedback=pred[j,5]-pred[j,2],fb_diff=pred[j,5]-pred[j,2]-(pred[i,5]-pred[i,2])))
    df=pd.DataFrame(raw); sc=pd.DataFrame(by); ct=pd.DataFrame(contrasts)
    assert len(df)==960 and len(sc)==96*19
    write(df,'predictions');write(sc,'decisions');write(ct,'contrasts')
    bounds=[]
    for (arm,task,r,phase),q in df.groupby(['arm','task','r','phase']):
        q=q.sort_values('drive')
        first=q.iloc[0]
        lead=q.iloc[1].drive-first.drive
        extra=first.full-first.drive
        certified=lead>extra
        same=first.full<=q.full.min()+1e-12
        assert not certified or same
        bounds.append(dict(arm=arm,task=task,r=r,phase=phase,lead=lead,extra=extra,
                           certified=certified,same=same))
    write(pd.DataFrame(bounds),'bounds')
    group=sc.groupby(['arm','task','phase','method'])[['train','test','later','off','initial']].mean().reset_index()
    write(group,'means')
    print('TEST by stage')
    print(group[group.arm==0].pivot(index=['task','phase'],columns='method',values='test').round(5).to_string())
    main=ct[(ct.arm==0)&ct.other.isin(['drive','add','energy','fixed'])]
    out=[]
    for (task,name),d in main.groupby(['task','other']):
        z=d.groupby('r').rel.mean()
        wins=int((z>0).sum()); losses=int((z<0).sum())
        pv=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
        out.append(dict(task=task,other=name,p=pv,wins=wins,losses=losses,ties=16-wins-losses,
            changed=d.change.sum(),gain=d.gain.mean(),relative=d.rel.mean(),late=d.rel32.mean(),
            on_diff=d.rel[d.change==1].mean()if d.change.sum()else 0.))
    stats=pd.DataFrame(out).sort_values('p')
    stats['holm']=np.minimum(1.,np.maximum.accumulate(stats.p.to_numpy()*np.arange(12,0,-1)))
    write(stats,'primary')
    print(stats.round(6).to_string(index=False))
    summary=ct.groupby(['arm','other']).agg(changes=('change','sum'),relative=('rel','mean'),later=('rel32','mean'),
        local=('scaled','mean'),when_changed=('rel',lambda d:d[d!=0].mean()if (d!=0).any()else 0.)).reset_index()
    write(summary,'all_changes')
    print(summary.round(6).to_string(index=False))
    disagreements=ct[(ct.other.isin(['drive','energy']))&(ct.change==1)]
    write(disagreements,'switches')
    print(disagreements[['task','r','phase','arm','other','full','alt','train','gain','rel','local','delta']].round(6).to_string(index=False))
    assert np.all(ct[ct.other=='drive'].local>=-1e-7)
    assert np.all(ct[ct.other=='drive'].local<=ct[ct.other=='drive'].feedback+5e-6)
    print('bounds checked')
if __name__=='__main__':main()
