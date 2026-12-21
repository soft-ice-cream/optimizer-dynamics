"""Paired, stratified delta-method intervals. No independent-seed multiplication."""
import numpy as np
import csv
from data import WORK,OUT,load,SIZES,REGIMES

def write(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def stats(a,b,group):
    assert len(a)==len(b)==len(group)
    group=group.astype(int)
    ratio=a.mean()/b.mean()
    residual=(a-ratio*b)/b.mean()
    counts=np.bincount(group)
    means=np.bincount(group,weights=residual)/np.maximum(counts,1)
    assert (counts[group]>1).all()
    v=(((residual-means[group])**2)*(counts[group]/(counts[group]-1))).sum()/len(a)**2
    lo,hi=ratio+np.array([-1,1])*1.96*np.sqrt(v)
    return dict(mse=a.mean(),reference_mse=b.mean(),ratio=ratio,ratio_upper=hi,
                gain_pct=100*(1-ratio),low_pct=100*(1-hi),high_pct=100*(1-lo))

def get(file):
    with np.load(WORK/(file+'.npz')) as f: return dict(f)

metrics,compare,freq,panel,seeds=[],[],[],[],[]
for band in (2,1):
    for split in ('test','fresh','stress'):
        if split=='test':
            d=load(band,'test')
            records={**get(f'track_{band}_test'),**get(f'v2_{band}_test'),**get(f'pf_{band}')}
            pairs=[('EKF_bank',k) for k in ('chirp_six','static_six','EKF','UKF','UKF_bank','GM_bank','PF256')]
            pairs+=[('GM_bank',k) for k in ('unit','exp','bygap','GM_fixedbank')]
        else:
            d=get(f'expert_{band}_{split}')
            records=get(f'probe_{band}_{split}')
            pairs=[('safe_augmented',k) for k in ('base','safe_likelihood','safe_small','safe_wide','safe_evidence','safe_variance','safe_global','likelihood')]
            pairs+=[('safe_evidence',k) for k in ('safe_global','safe_wide','safe_likelihood','base')]
            pairs+=[('evidence','global')]
            pairs+=[('augmented',k) for k in ('likelihood','wide','evidence','variance','base')]
            pairs+=[(k,'base') for k in ('likelihood','safe_likelihood','safe_small','safe_wide')]
        y,L,h=d['y'],d['linked'],d['h']
        n=len(y)
        m=np.arange(n)//SIZES['test']
        group=m*6+np.arange(n)%6
        assert n==len(REGIMES)*SIZES['test']
        whole=h>0
        strata={'all':whole,**{r:m==i for i,r in enumerate(REGIMES)},
                **{f'h{k}':h==k for k in (16,64,128)}}
        losses={}
        br={}
        pack=dict(y=y,h=h,linked=L,broken=d['broken'],regime=m)
        for name,z in records.items():
            if not np.iscomplexobj(z):
                if name.endswith('_f'):
                    e=abs(z-d['f'])
                    for tag,mask in strata.items():
                        freq.append(dict(band=band,condition=tag,method=name,mae=e[mask].mean(),
                                         rmse=np.sqrt((e[mask]**2).mean())))
                continue
            assert np.isfinite(z).all()
            pack['pred_'+name]=z.astype('complex64')
            loss=np.abs(z.T-y)**2
            if z.ndim==2:
                for s,l in zip([161,271,389,491,593],loss):
                    seeds.append(dict(split=split,band=band,method=name,seed=s,mse=l.mean()))
            losses[name]=loss.reshape(-1,n).mean(0)
            br[name]=(np.abs(z.T-d['broken'])**2).reshape(-1,n).mean(0)
        np.savez_compressed(OUT/f'paired_{band}_{split}.npz',**pack)
        for tag,mask in strata.items():
            for name,v in losses.items():
                metrics.append(dict(split=split,band=band,condition=tag,method=name,n=mask.sum(),
                    mse=v[mask].mean(),linked=v[mask&L].mean(),independent=v[mask&~L].mean(),
                    broken=br[name][mask&L].mean()))
            for label,labelmask,src in [('balanced',whole,losses),('linked',L,losses),
                                         ('independent',~L,losses),('broken',L,br)]:
                use=mask&labelmask
                for a,b in pairs:
                    compare.append(dict(split=split,band=band,condition=tag,group=label,
                        method=a,reference=b,n=use.sum(),**stats(src[a][use],src[b][use],group[use])))
        if split=='test':
            large=get(f'pf_large_{band}')
            idx=large['keep']
            B=abs(large['PF1024']-y[idx])**2
            for key in ['PF256','EKF','UKF','EKF_bank','GM_bank']:
                panel.append(dict(band=band,method=key,reference='PF1024',n=idx.sum(),
                                  **stats(losses[key][idx],B,group[idx])))
write('metrics',metrics)
write('paired',compare)
write('frequency',freq)
write('pf_subset',panel)
write('seeds',seeds)
for r in compare:
    if r['condition'] not in ('all','diffusion','switch'):continue
    k=r['method']
    b=r['reference']
    if r['split']=='test':
        if not (r['group']=='balanced' and ((r['condition']=='all' and b!='GM_fixedbank') or (r['condition']!='all' and k=='EKF_bank' and b in ('UKF','UKF_bank','chirp_six')))): continue
    else:
        if r['condition']!='all' or k!='safe_augmented' or (r['group']!='balanced' and b!='base'):continue
    print(r['split'],r['band'],r['condition'],r['group'],k,b,' '.join(str(round(r[f],4)) for f in ('mse','reference_mse','gain_pct','low_pct','high_pct')))
