"""Pre-specified tests and separate descriptive analyses. Run using numpy, pandas, scipy."""
from pathlib import Path
from math import comb
import numpy as np
import pandas as pd
from scipy.stats import binomtest

OUT=Path(__file__).resolve().parent/'out'
NAMES=('Digits','Wisconsin','Diabetes')
def read(prefix,nrows,key):
    d=pd.concat([pd.read_csv(f,float_precision='round_trip')
                   for f in sorted(OUT.glob(prefix+'_*.csv'))],ignore_index=True)
    assert len(d)==nrows and not d.duplicated(key).any() and not d.isna().any().any()
    assert np.isfinite(d.select_dtypes(include='number')).all().all()
    return d
def emit(df,name):
    df=df.copy()
    df['task']=df.task.map(dict(enumerate(NAMES)))
    df.to_csv(OUT/(name+'.csv'),index=False)

def tests():
    d=read('test',2160,['task','r','sampler','method'])
    grouped=d.groupby(['task','sampler','method'],as_index=False)
    a=grouped.agg(loss=('loss','mean'),metric=('metric','mean'),n=('loss','size'),
                  cosine=('cos','sum'),avg_K=('K','mean'))
    assert (a.n==20).all()
    emit(a,'performance')
    p=d[d.sampler=='rr'].pivot(index=['task','r'],columns='method',values='loss')
    rows=[]
    for t in range(3):
        # Same resampled split IDs for all matched comparisons, descriptive intervals only.
        ix=np.random.default_rng(161233+t).integers(20,size=(50000,20))
        b=p.loc[t]
        for m in ('mean','ema','hann','last'):
            y=b.kay.values
            x=b[m].values
            dif=y-x
            win=int(sum(dif<0)); lose=int(sum(dif>0));n=win+lose
            prob=binomtest(win,n,.5).pvalue if n else 1.
            exact=min(1.,sum(comb(n,i) for i in range(min(win,lose)+1))*2./(2**n))
            assert abs(exact-prob)<1e-12
            lo,hi=np.percentile(dif[ix].mean(1),[2.5,97.5])
            rows.append(dict(task=t,baseline=m,kay=y.mean(),ref=x.mean(),delta=dif.mean(),
                  pct=100*dif.mean()/x.mean(),median_delta=np.median(dif),
                  win=win,loss=lose,ties=20-n,p=prob,boot_lo=lo,boot_hi=hi))
    z=pd.DataFrame(rows)
    order=z.p.sort_values().index
    z.loc[order,'holm']=np.minimum(1.,np.maximum.accumulate(z.p.loc[order].values*np.arange(12,0,-1)))
    emit(z,'primary')
    print(z[['task','baseline','delta','pct','win','loss','p','holm']].to_string(index=False))

def mechanism():
    key=['task','sampler','K','r','method']
    d=read('trace',3*8*2*4*3,key)
    vals=['exact','linear','modal','boundary','remainder','predvar','test']
    assert np.allclose(d.modal,d.boundary+d.remainder+d.cross,rtol=1e-11,atol=1e-22)
    assert np.all(d['cross'].abs()<=2*np.sqrt(d.remainder*d.boundary)+1e-15)
    assert np.allclose(d.test,d.center+d.dispersion)
    tan=read('tangent',3*8*4*2,[i for i in key if i!='sampler'])
    print('tangent maximum absolute error',tan.maxerr.max())
    assert tan.maxerr.max()<2e-6
    a=d.groupby(['task','sampler','K','method'],as_index=False)[vals+['cross','stat']].mean()
    emit(a,'mechanism')
    rows=[];post=[]
    for (t,s,k),g in d.groupby(['task','sampler','K']):
        z=g.set_index(['method','r']).sort_index()
        u=z.loc['mean'];v=z.loc['kay']
        changes=(v[vals].mean()/u[vals].mean()).to_dict()
        cnt=int((v.predvar<u.predvar).sum())
        assert len(u)==len(v)==8
        rows.append(dict(task=t,sampler=s,K=k,**changes,pred_better=cnt,
                     median_pred_ratio=(v.predvar/u.predvar).median(),
                     resid_over_modal=u.remainder.mean()/u.modal.mean(),
                     cross_over_modal=u.cross.mean()/u.modal.mean()))
        if s=='rr':
            f=tan[(tan.task==t)&(tan.K==k)].set_index(['method','r']).sort_index()
            x=u.linear; y=v.linear
            row=dict(task=t,K=k,exact=changes['exact'],linear=changes['linear'])
            for name in ['centered','drift']:
                aa=f.loc['mean'][name];bb=f.loc['kay'][name]
                row[name]=bb.mean()/aa.mean()
                row[name+'_worse']=int((bb>aa).sum())
            post.append(dict(**row,modal=changes['modal'],predvar=changes['predvar'],
                          common_worse=int((y>x).sum()),real_worse=int((v.modal>u.modal).sum())))
    emit(pd.DataFrame(rows),'ratios')
    emit(pd.DataFrame(post),'interventions')
    mix=read('mixture',3*8*2*2,key)
    assert np.allclose(mix.gap+mix.mixture,mix.risk,atol=1e-15,rtol=1e-15)
    mm=mix.merge(d,on=key,validate='one_to_one')
    assert len(mm)==len(mix) and np.max(abs(mm.test-mm.risk))<3e-6
    r=mm[mm.task==2]
    assert np.allclose(r.gap,r.predvar*63/128,rtol=.0003,atol=1e-11)
    print('maximum loss discrepancy in double readout',mix.replay.max())
    groups=['task','sampler','method']
    z=mix.groupby(groups)[['risk','mixture','gap']].mean().reset_index()
    z['gap_pct']=100*z.gap/z.risk
    emit(z,'budget')
    u=z[z.method=='mean'].set_index(['task','sampler'])
    v=z[z.method=='kay'].set_index(['task','sampler'])
    dif=(v[['risk','mixture','gap']]-u[['risk','mixture','gap']]).add_prefix('delta_')
    dif['risk_pct']=dif.delta_risk/u.risk*100
    dif['gap_pct_of_risk']=dif.delta_gap/u.risk*100
    emit(dif.reset_index(),'budget_delta')
    print(dif.to_string())
    terminal=read('terminal',3*8*2*4,['task','sampler','r','epoch'])
    assert np.allclose(terminal.risk,terminal.mixture+terminal.gap)
    t=terminal.groupby(['task','sampler','epoch'])[['risk','mixture','gap']].mean().reset_index()
    t['gap_pct']=100*t.gap/t.risk
    emit(t,'endpoint')
    last=t[t.epoch==48].set_index(['task','sampler'])
    comp=(u[['risk','mixture','gap']]-last[['risk','mixture','gap']]).add_prefix('mean_minus_last_')
    comp['relative_gap_removed']=1-u.gap/last.gap
    comp['risk_pct']=comp.mean_minus_last_risk/last.risk*100
    emit(comp.reset_index(),'averaging')
    print(comp.to_string())
    keys=['task','sampler','epoch','r']
    early=read('early',3*8*2*7,keys+['K'])
    hit=early.merge(terminal,on=keys,suffixes=('','_end'),validate='many_to_one')
    assert len(hit)==len(early)
    hit['win']=(hit.risk<hit.risk_end).astype(int)
    sm=hit.groupby(['task','sampler','epoch','K']).agg(
         risk=('risk','mean'),risk_end=('risk_end','mean'),gap=('gap','mean'),
         gap_end=('gap_end','mean'),wins=('win','sum')).reset_index()
    sm['relative_gap_removed']=1-sm.gap/sm.gap_end
    sm['risk_pct']=100*(sm.risk-sm.risk_end)/sm.risk_end
    sm['gap_pct']=100*sm.gap/sm.risk
    sm['mean_pred_loss_change']=(sm.risk-sm.gap)-(sm.risk_end-sm.gap_end)
    emit(sm,'short_windows')
def sensitivity():
    d=pd.read_csv(OUT/'audit.csv')
    errs=['val0_delta','val1_delta','test_loss_delta']
    assert len(d)==2160 and d[errs].notna().all().all()
    flags=d[d[errs].abs().max(axis=1)>=.0001]
    print('Audit flags, cut 1e-4',len(flags),flags.groupby(['task','sampler','split']).size().to_dict())
    b=pd.read_csv(OUT/'reselect.csv')
    assert len(b)==720
    a=pd.read_csv(OUT/'one_step.csv')
    assert len(a)==len(flags.groupby(['task','sampler','split']))*3*2144
    assert a[['local_w','local_v']].max().max()<1e-12
    c=pd.read_csv(OUT/'replay_flags.csv')
    assert len(c)==len(flags)*3 and c.fp32_abs.max()<1.e-6
    rows=[]
    for s in ('rr','iid'):
        subset=d[(d.task==0)&(d.sampler==s)].copy()
        omit=flags.loc[flags.sampler==s,'split'].unique()
        for k in ('original','same_choice64','reselect64','drop_flagged'):
            if k=='reselect64':
                f=b[b.sampler==s].pivot(index='r',columns='method',values='loss')
            else:
                u=subset[~subset.split.isin(omit)].copy() if k=='drop_flagged' else subset.copy()
                if k=='same_choice64':u.test_loss+=u.test_loss_delta
                f=u.pivot(index='split',columns='method',values='test_loss')
            for ref in ('mean','ema','hann','last'):
                diff=f.kay-f[ref]
                rows.append(dict(sampler=s,analysis=k,n=len(f),ref=ref,kay=f.kay.mean(),
                    baseline=f[ref].mean(),change_pct=diff.mean()/f[ref].mean()*100,
                    wins=int((diff<0).sum()),losses=int((diff>0).sum())))
    pd.DataFrame(rows).to_csv(OUT/'sensitivity.csv',index=False)

if __name__=='__main__':
    tests()
    mechanism()
    sensitivity()
