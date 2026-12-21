"""Independent repeats and the fixed family of paired tests, plus diagnostics."""
from crossdyn_score import *
from scipy.stats import ttest_1samp,binomtest
from paired_stats import adjust

def paired_effect(law,key,ref,metric,d,primary):
    mean,lo,hi=ci(d)
    pos,neg=int((d>0.).sum()),int((d<0.).sum())
    p=float(ttest_1samp(d,0.).pvalue) if d.std()>1.e-14 else float(abs(mean)<1.e-14)
    sign=float(binomtest(pos,pos+neg).pvalue) if pos+neg else 1.
    return dict(law=law,key=key,other=ref,metric=metric,mean=mean,low=lo,high=hi,
                positive=pos,negative=neg,p=p,sign=sign,primary=int(primary),holm='',sign_holm='')

def raw():
    results=[];timing=[];energy=[];peaks=[];diff=[];means=[];labelmeans=[]
    cases_seen=set()
    for law,u in cases(False):
        s=seed(law,u)
        assert s not in cases_seen
        cases_seen.add(s)
        d=load(path(OUTPUTS,law,u))
        cfg=restore(law,u)
        assert str(d['law'])==law and int(d['u'])==u and int(d['seed'])==s
        assert list(d['names'])==names(law) and list(d['labels'])==LABELS
        assert d['stats'].shape==(len(names(law)),len(ps.METRICS))
        assert np.isfinite(d['stats']).all() and np.isfinite(d['errors']).all()
        assert np.max(abs(np.diag(d['cov'])-d['stats'][:,1]**2))<1.e-9
        assert d['errors'][:,3].min()>.0 and d['errors'][:,6].min()>0.
        for i,name in enumerate(names(law)):
            row=dict(law=law,u=u,seed=s,key=name)
            results.append(dict(**row,**dict(zip(ps.METRICS,d['stats'][i]))))
            c=cfg.get(name,{})
            timing.append(dict(**row,**dict(zip(CHECK,d['errors'][i])),n=int(c.get('n',0)),
                            steps=int(c.get('steps',0)),fit_s=float(c.get('seconds',0.)),
                            export_err=float(c.get('err',0.)),base_eval_s=float(d['base_seconds'])))
        for i,key in enumerate(LABELS):
            a,b,c,gap,error=d['label_stats'][i]
            energy.append(dict(law=law,u=u,seed=s,label=key,second=a,weak=b,integrated=c,
                               conditional_gap=gap,quadrature_error=error))
        peaks.append(dict(law=law,u=u,train=d['peak'][0],test=d['peak'][1]))
    assert len(cases_seen)==3*REPS and np.diff(sorted(cases_seen)).min()>=100000
    for law in LAW:
        for label in LABELS:
            for metric in ('second','weak','integrated','conditional_gap'):
                x=np.array([r[metric] for r in energy if r['label']==label and r['law']==law])
                mid,lo,hi=ci(x)
                labelmeans.append(dict(law=law,label=label,metric=metric,mean=mid,low=lo,high=hi))
        for metric in ps.METRICS:
            allx={}
            for key in names(law):
                rr=[x for x in results if x['key']==key and x['law']==law]
                assert [r['u'] for r in rr]==list(range(REPS))
                xx=allx[key]=np.array([r[metric] for r in rr])
                mid,lo,hi=ci(xx)
                means.append(dict(law=law,key=key,metric=metric,mean=mid,low=lo,high=hi,sd=xx.std(ddof=1)))
            if metric not in ('gain','coverage90','mse','KS'):continue
            group=pairs(law)
            assert len(group)==len(set(group))
            extra=[(MAIN,x) for x in names(law) if x!=MAIN]
            extra.extend([('scale:joint/int','scale_large'),('flow:joint/prior3','flow:fm_large'),
                          ('flow:joint/time','flow:dynamic/time'),('exp:joint/int','exp'),
                          ('mix:joint/weak','mix:joint/prior'),('mix:joint/weak','mix'),
                          ('scale:joint/int','scale:latent'),('grid144','grid')])
            for key,base in dict.fromkeys(group+extra):
                delta=allx[key]-allx[base]
                diff.append(paired_effect(law,key,base,metric,delta,metric=='gain'and(key,base)in group))
    assert adjust(diff)==36
    signs=[dict(primary=q['primary'],p=q['sign'],holm='')for q in diff]
    assert adjust(signs)==36
    for u,r in zip(diff,signs):u['sign_holm']=r['holm']
    return dict(raw=results,numeric=timing,labels=energy,peaks=peaks,comparison=diff,means=means,labelmeans=labelmeans)

def report():
    out=raw()
    for name,rows in out.items():save('crossdyn_'+name,rows)
    planned=[q for q in out['comparison'] if q['primary']]
    for q in planned:
        print(q['law'],q['key'],q['other'],*[round(float(q[t]),7)for t in ('mean','low','high','positive','holm')])
    for field in ('holm','sign_holm'):
        print(field,'positive',sum(r[field]<.05 and r['mean']>0 for r in planned),
              'negative',sum(r[field]<.05 and r['mean']<0 for r in planned))
    print({k:(min if k in ('global_jacobian','min_jac') else max)(r[k]for r in out['numeric'])
           for k in CHECK+['export_err']})
if __name__=='__main__':report()
