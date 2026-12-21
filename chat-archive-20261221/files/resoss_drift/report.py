"""Run after pilot.py, switch.py, balanced.py, checkpoints.py and recheck.py.
No main training packages required. All differences use RR minus IID."""
from pathlib import Path
import numpy as np
import pandas as pd
import json,sys
from scipy.special import logsumexp
from scipy.stats import binomtest
OUT=Path(__file__).resolve().parent/'out'
def read(s):
    return pd.read_csv(OUT/(s+'.csv'),float_precision='round_trip')
def write(df,s):
    df.to_csv(OUT/(s+'.csv'),index=False)
def paired(a):
    a=np.asarray(a)
    n=len(a)
    rng=np.random.default_rng(618832)
    vals=a[rng.integers(n,size=(50000,n))].mean(1)
    win=int(sum(a<0));loss=int(sum(a>0))
    p=binomtest(win,win+loss).pvalue if win+loss else 1.
    loo=(a.sum()-a)/(n-1)
    return dict(n=n,delta=a.mean(),med=np.median(a),lo=np.quantile(vals,.025),hi=np.quantile(vals,.975),
                loo_min=loo.min(),loo_max=loo.max(),neg=win,pos=loss,p=p)
def switches():
    a=read('switch_grid')
    s=read('switch_parts')
    ep=read('switch_epochs')
    names=['risk','mix','gap']
    assert len(a)==128 and len(s)==32 and len(ep)==128
    for z in a,s,ep:
        assert np.allclose(z.risk,z.mix+z.gap,rtol=1.e-11,atol=1.e-14)
    out=[]
    v=a[a['mask']==15].set_index('r')[names]-a[a['mask']==0].set_index('r')[names]
    assert np.allclose(s.groupby('r')[names].sum(),v)
    val=ep.loc[ep.groupby(['mode','r']).val.idxmin()]
    for t,y in [('fixed48',v),('select_val',val[val['mode']=='rr'].set_index('r')[names]-
                              val[val['mode']=='iid'].set_index('r')[names])]:
        for n in names:out.append(dict(compare=t,metric=n,**paired(y[n])))
    for i,q in s.groupby('block'):
        for n in names:out.append(dict(compare='block'+str(i),metric=n,**paired(q[n])))
    write(pd.DataFrame(out),'switch_summary')
    write(val,'switch_val')
    print(pd.DataFrame(out)[['compare','metric','delta','lo','hi','neg']].round(7).to_string(index=False))
    print(val.groupby('mode')[['epoch','risk','mix','gap']].mean().to_string())
def force():
    a=read('probe_balanced')
    assert len(a)==8
    names=['delta_mix','delta_gap','delta_risk','back_nonlin','back_corr','back_sampling','readout','back_err']
    assert a.back_sampling.abs().max()<2e-7 and a.back_err.abs().max()<2e-7
    np.testing.assert_allclose(a.delta_mix,a[['back_nonlin','back_corr','back_sampling','readout','back_err']].sum(1),atol=1e-14)
    stats=pd.DataFrame([dict(metric=n,**paired(a[n]))for n in names])
    write(stats,'balance_summary')
    print(stats[['metric','delta','neg','lo','hi']].to_string(index=False))
def pilot(secondary=False):
    prefixname='boundary' if secondary else 'cifar'
    target='boundary' if secondary else 'pilot'
    val=read(prefixname+'_val')
    best=json.loads((OUT/(prefixname+'_choice.json')).read_text())
    assert len(val)==24
    sm=val.groupby(['mode','eta'],as_index=False)[['loss','acc']].mean()
    for name,d in sm.groupby('mode'):
        assert best[name]==d.loc[d.loss.idxmin(),'eta']
    write(sm,target+'_validation')
    if secondary and set(best.values())=={.003}:
        print(sm.to_string(index=False))
        return
    test=read(prefixname+'_test')
    assert len(test)==(48 if secondary else sum(len({.01,e})*24 for e in best.values()))
    assert set(val.r)=={0,1} and set(test.r)==set(range(2,8))
    assert not pd.concat([val,test]).duplicated(['r','mode','eta','j']).any()
    with np.load(OUT/'cifar_ids.npz')as d:
        assert len(np.unique(np.r_[d['train'],d['val']]))==3920
    rows=[]
    for t in range(8):
        with np.load(OUT/f'{prefixname}_{t}.npz')as z:
            table=val if t<2 else test
            y=z['y']; n=len(y)
            assert n==(2000 if t<2 else 10000)
            assert np.all(np.bincount(y)==n//10)
            prefix=z['prefix'].astype(float)
            for (name,eta),g in table[table.r==t].groupby(['mode','eta']):
                lp=z[f'{name}_{eta}'].astype(float)
                k=len(lp)
                assert k==(2 if t<2 else 4)
                assert np.isfinite(lp).all() and np.max(abs(logsumexp(lp,axis=-1)))<1e-6
                truth=lp[:,np.arange(n),y]
                ce=-truth.mean(1)
                ac=(lp.argmax(-1)==y).mean(1)
                assert np.max(abs(ce-g.sort_values('j').loss.values))<1e-6
                assert np.max(abs(ac-g.sort_values('j').acc.values))<=1/n+1e-9
                if t<2:continue
                mix=-np.mean(logsumexp(truth,axis=0)-np.log(k))
                leave=np.array([-np.mean(logsumexp(np.delete(truth,i,axis=0),axis=0)-np.log(k-1))for i in range(k)])
                jack=k*mix-(k-1)*leave.mean()
                assert ce.mean()>=mix-1e-12
                rows.append(dict(r=t,mode=name,eta=eta,risk=ce.mean(),mix=mix,gap=ce.mean()-mix,
                                 jack=jack,acc=g.acc.mean(),ens_acc=(logsumexp(lp,axis=0).argmax(1)==y).mean(),
                                 base_loss=-prefix[np.arange(n),y].mean(),base_acc=(prefix.argmax(1)==y).mean(),
                                 branch_sd=ce.std(ddof=1)))
    z=pd.DataFrame(rows)
    write(z,target+'_per_prefix')
    summary=[];detail=[]
    settings=[('boundary',best)] if secondary else [('fixed',{m:.01 for m in best}),('tuned',best)]
    for tag,rates in settings:
        g={m:z[(z['mode']==m)&(z.eta==eta)].set_index('r').sort_index()for m,eta in rates.items()}
        assert all(len(a)==6 for a in g.values())
        for metric in ('risk','mix','gap','jack','acc','ens_acc'):
            a=g['rr'][metric];b=g['iid'][metric]
            summary.append(dict(setting=tag,metric=metric,rr=a.mean(),iid=b.mean(),**paired(a-b)))
            detail.extend(dict(setting=tag,r=i,metric=metric,rr=a[i],iid=b[i],delta=a[i]-b[i])for i in a.index)
    tab=pd.DataFrame(summary)
    write(tab,target+'_summary')
    write(pd.DataFrame(detail),target+'_diffs')
    print(sm.to_string(index=False))
    print(tab[['setting','metric','rr','iid','delta','lo','hi','neg','p']].round(6).to_string(index=False))
    print('prefix',z[['base_loss','base_acc']].mean().to_dict())
if __name__=='__main__':
    for tag in (sys.argv[1:] or ['switch','force','pilot','boundary']):
        {'switch':switches,'force':force,'pilot':pilot,'boundary':lambda:pilot(True)}[tag]()
