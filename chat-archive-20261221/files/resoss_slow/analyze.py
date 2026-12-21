"""Primary metrics, instrument contrasts, calibration and failure modes from fixed paired losses."""
from features import weights
from study import *
import numpy as np, csv
from functools import lru_cache
S=OUT/'scores'
def write(name,rows):
    if not rows:return
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        names=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=names)
        w.writeheader();w.writerows(rows)
def read(tag,case='main'):
    with np.load(S/f'{tag}_{case}.npz') as f:d=dict(f)
    file=S/f'{tag}_extra.npz'
    if case=='main' and file.exists():
        with np.load(file) as f:
            for k in ('note','ids','h','loss_v3','loss_wide_cv'):
                assert np.array_equal(d[k],f[k])
            d['models']=np.concatenate([d['models'],np.asarray(EXTRA)])
            d.update({k:f[k] for k in f.files if k not in d})
    return d
def clusters(ids,notes):
    un,first,inv,cnt=np.unique(notes,return_index=True,return_inverse=True,return_counts=True)
    group,idx,sizes=np.unique(ids[first],return_inverse=True,return_counts=True)
    assert np.array_equal(ids[first][inv],ids)
    a=np.zeros((len(group),len(ids)))
    a[idx[inv],np.arange(len(ids))]=1./(cnt[inv]*sizes[idx][inv])
    assert np.allclose(a.sum(1),1.)
    return group,a
@lru_cache(None)
def boot(n):
    return np.random.default_rng(99031+n).multinomial(n,np.full(n,1/n),20000).astype(float)/n
def contrast(p,q,bootstrap=True):
    n=len(p);a=p.mean();b=q.mean()
    result=dict(mse=a,ref=b,gain=b-a,pct=100*(1-a/b),wins=int(np.sum(q>p)),groups=n)
    if n>1 and bootstrap:
        w=boot(n)
        A=w@p;B=w@q
        lo,hi=np.quantile(B-A,[.025,.975])
        l,h=np.quantile(100*(1-A/B),[.025,.975])
        result.update(lo=lo,hi=hi,pct_lo=l,pct_hi=h)
    return result
def signflip(delta):
    # Under pairwise exchangeability, exact enumeration; unit is an instrument type.
    n=len(delta);assert 0<n<=16
    flip=1.-2.*((np.arange(2**n,dtype=np.int32)[:,None]>>np.arange(n))&1)
    return float(np.mean(np.abs(flip@delta)>=abs(delta.sum())-1.e-13))
def holm(items):
    adj=0.
    for j,item in enumerate(sorted(items,key=lambda r:r['p'])):
        adj=max(adj,min(1.,item['p']*(len(items)-j)))
        item['holm']=adj
def masked(d,mask,dataset,group,methods,phys=False):
    if not mask.any():return []
    w=np.ones(mask.sum())/mask.sum() if phys else clusters(d['ids'][mask],d['note'][mask])[1].mean(0)
    rows=[]
    for name in methods:
        m=d['loss_'+name][:,mask].mean(0,dtype=float)
        rows.append(dict(dataset=dataset,group=group,n=mask.sum(),units=len(np.unique(d['ids'][mask])),
            method=name,mse=w@m.mean(1),**{'h'+str(h):v for h,v in zip(d['h'],w@m)}))
    return rows
def gain_stats(d,tag,w,base):
    score=d['diag_value'].astype('d')
    obs=d['loss_proj_base'].mean(0,dtype=float)-d['loss_'+base].mean(0,dtype=float)
    predictors={'predicted_gain':score,'predicted_coherence':d['diag_predicted_q'],
                'history_coherence':np.broadcast_to(d['coherence'][:,None],score.shape)}
    a=np.broadcast_to(w[:,None],score.shape).ravel()/score.shape[1]
    g=obs.ravel()
    results=[]
    for name,est in predictors.items():
        e=est.ravel().astype(float)
        order=np.argsort(e,kind='stable')
        q=np.cumsum(a[order])-.5*a[order]
        bins=np.empty(len(e),int);bins[order]=np.minimum(9,(q*10).astype(int))
        dif=e-a@e;dif2=g-a@g
        corr=(a@(dif*dif2))/np.sqrt((a@(dif*dif))*(a@(dif2*dif2)))
        for j in [-1,*range(10)]:
            keep=np.ones(len(a),bool) if j<0 else (bins==j)
            if not keep.any():continue
            weight=a[keep]/a[keep].sum()
            results.append(dict(dataset=tag,score=name,decile=j+1,mass=a[keep].sum(),n=keep.sum(),
                mean_score=weight@e[keep],mean_pred_gain=weight@score.ravel()[keep],
                actual_gain=weight@g[keep],better=weight@(g[keep]>0),worse=weight@(g[keep]<0),
                covariance_clipped=weight@d['diag_cov_clip'].ravel()[keep],correlation=corr))
    return results
def paired_vib(d):
    rows=[]
    g=d['ids'];p=d['pitch'];v=d['vibrato']
    for method in d['models']:
        x=d['loss_'+method].mean((0,2),dtype=float)
        for s in np.unique(g):
            a=[]
            for j in np.unique(p[g==s]):
                idx=(g==s)&(p==j)
                if (idx&v).any() and (idx&~v).any():a.append([x[idx&~v].mean(),x[idx&v].mean()])
            if a:
                low,high=np.mean(a,0)
                rows.append(dict(method=method,source=s,pairs=len(a),flat=low,vibrato=high,change=high-low))
    return rows
def analyze():
    table=[];paired=[];instrument=[];sub=[];lags=[];byseed=[];primary=[];cal=[];physical=[];vib=[];mech=[]
    for tag,case in all_jobs('physics')+all_jobs('audio')+all_jobs('rotor'):
        if not (S/f'{tag}_{case}.npz').exists():continue
        d=read(tag,case)
        ds=tag if case=='main' else tag+'_'+case
        rotor=tag.startswith('rotor')
        phys=tag in ('test','stress')
        n=len(d['ids'])
        if phys:
            group=np.arange(n)
            W=None;w=np.full(n,1./n)
        else:
            group,W=clusters(d['ids'],d['note']);w=W.mean(0)
            assert np.allclose(w,weights(d['ids'],d['note'])/n)
        methods=list(map(str,d['models']))
        rows={}
        for name in methods:
            loss=d['loss_'+name].astype(float)
            risk=loss.mean(0)
            macro=w@risk
            indiv=risk.mean(1) if phys else W@risk.mean(1)
            rows[name]=indiv
            seed=loss.mean(-1)@w
            assert abs(macro.mean()-indiv.mean())<1.e-10 and abs(seed.mean()-macro.mean())<1.e-10
            rec=dict(dataset=ds,method=name,rows=n,notes=len(np.unique(d['note'])),units=len(group),seeds=len(seed),
                     mse=indiv.mean(),sd=seed.std(ddof=1) if len(seed)>1 else None,
                     **{'h'+str(h):v for h,v in zip(d['h'],macro)})
            if 'amp_'+name in d:
                if not phys:
                    denom=W@d['target_energy']
                    # A group with zero total target energy has no defined normalised score.
                    amp=((W@d['amp_'+name])/denom).mean() if np.all(denom>0.) else None
                    rec.update(amp_nmse=amp,angle=w@d['angle_'+name],zero_energy_groups=int((denom==0).sum()))
            if phys:rec.update(clean=w@d['clean_'+name])
            table.append(rec)
            for j,v in enumerate(seed):
                byseed.append(dict(dataset=ds,method=name,seed=d['seeds'][j] if len(seed)>1 else None,mse=v))
            if not phys:
                m=W@risk
                for idx,g in enumerate(group):
                    instrument.append(dict(dataset=ds,method=name,unit=g,
                        count=int((d['ids']==g).sum()),mse=indiv[idx],
                        **{'h'+str(h):v for h,v in zip(d['h'],m[idx])}))
        main='phys_proj' if phys else 'proj'
        if main not in rows:continue
        for name,x in rows.items():
            if main==name or x.mean()<1.e-15:continue
            if phys:
                e=x-rows[main]
                se=e.std(ddof=1)/np.sqrt(n)
                physical.append(dict(dataset=ds,method=main,ref_method=name,
                    **contrast(rows[main],x,False),lo=e.mean()-1.96*se,hi=e.mean()+1.96*se))
            else:
                r=dict(dataset=ds,method=main,ref_method=name,**contrast(rows[main],x,not rotor))
                paired.append(r)
                if ds=='sol2' and name in HOLM:
                    primary.append(dict(**r,p=signflip(x-rows[main])))
        # Matched backbone and explicit-drift contrasts.
        for method,other in [('projgru','aligned'),('projlinoss','linoss'),('projtcn','tcn'),
                ('projattention','attention'),('projgru','grublend'),('projlinoss','linblend'),
                ('selection','self'),('selection','relative'),('blend','aligned'),('proj','wide_cv_clip')]:
            if not phys and method in rows and other in rows:
                if method=='proj':continue
                paired.append(dict(dataset=ds,method=method,ref_method=other,**contrast(rows[method],rows[other],not rotor)))
        cal+=gain_stats(d,ds,w,main)
        if case!='main':continue
        flags={'high':d['coherence']>=.8,'low':d['coherence']<.8,
            'silent_reference_present':d['silent_ref'].any(1),'no_silent_reference':~d['silent_ref'].any(1)}
        if phys:
            for a in (0,1):
                for b in (0,1):
                    flags[f'shared_{a}_nonlinear_{b}']=(d['shared']==a)&(d['nonlinear']==b)
        if 'tuned' in d:flags.update(digital=d['tuned'],original=~d['tuned'])
        if tag=='blind2':flags.update(same_and_matched=d['same']&d['overlap'],other=~(d['same']&d['overlap']))
        if tag=='sol2':
            v=read('blind2')
            flags.update(same_and_matched=np.isin(d['note'],v['note'][v['same']&v['overlap']]))
        if rotor:
            flags['eligible']=d['eligible']
            for s in np.unique(d['ids']):
                mask=d['ids']==s
                good=mask&d['eligible']
                mech.append(dict(dataset=ds,unit=s,rows=int(mask.sum()),eligible=int(good.sum()),records=len(set(d['note'][good]))))
                if good.any():sub+=masked(d,good,ds,'pass_'+s,methods)
        if tag=='vibrato2':vib=paired_vib(d)
        for key,mask in flags.items():sub+=masked(d,mask,ds,key,methods,phys)
        if tag in DATA_MAIN:
            for name in ('factor_proj','raw','blend','selection','jointgru','wide_cv_clip','v3'):
                p=W@d['loss_proj'].mean(0,dtype=float);q=W@d['loss_'+name].mean(0,dtype=float)
                for j,h in enumerate(d['h']):
                    lags.append(dict(dataset=ds,ref_method=name,h=h,**contrast(p[:,j],q[:,j])))
    if primary:
        assert len(primary)==len(HOLM)
        holm(primary)
        for row in primary:print('{ref_method:<17} {mse:.5f} vs {ref:.5f} {pct:+.2f}% [{pct_lo:+.2f}, {pct_hi:+.2f}], {wins:2}/14, Holm {holm:.5g}'.format(**row))
    for name,rows in [('metrics',table),('instrument',instrument),('seeds',byseed),('paired',paired),
        ('physical_paired',physical),('subgroups',sub),('confirm',primary),('gaps',lags),
        ('gain',cal),('articulation',vib),('rotor_pass',mech)]:write(name,rows)
if __name__=='__main__':analyze()
