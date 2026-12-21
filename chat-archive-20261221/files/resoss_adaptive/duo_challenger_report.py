"""Blind hard truth evaluation of independent posterior calibrators and bounded splines."""
from common import *
from duo_challenger_study import *
from scipy.stats import ttest_1samp,binomtest
from paired_stats import adjust
def compare(v):
    a,l,h=ci(v)
    pos=int(np.sum(v>0.))
    nz=int(np.sum(v!=0.))
    s=binomtest(pos,nz).pvalue if nz else 1.
    p=ttest_1samp(v,0.).pvalue if np.std(v)>1.e-16 else float(abs(a)<1.e-16)
    return dict(delta=a,lo=l,hi=h,plus=pos,nz=nz,p=p,sign=s)
def report():
    rows=[];checks=[];fits=[];pairs=[];summary=[];timing=[]
    for m in (1,2,3):
        blocks=[]
        for u in range(R):
            z=load(score_file(m,u));d=load(model_file(m,u))
            assert z['n']==TEST and z['seed']==seed(m,u) and d['seed']==seed(m,u)+7000
            assert list(z['names'])==NAMES and list(d['names'])==NAMES
            assert np.isfinite(z['stat']).all() and np.max(abs(z['stat'][:,1]**2-np.diag(z['cov'])))<1.e-8
            metrics=list(z['metrics'])
            blocks.append(z['stat'])
            for j,k in enumerate(NAMES):
                rows.append(dict(m=m,u=u,key=k,seed=seed(m,u),**dict(zip(metrics,z['stat'][j]))))
                t=dict(zip(('seconds','log','mean1','mean2','prob','mass','count','KS1','KS2','corr'),z['num'][j]))
                checks.append(dict(m=m,u=u,key=k,base=float(z['base']),**t))
                cfg=d.get(k,{})
                n=int(cfg.get('n',0))
                ft={q:float(cfg.get(q,0.))for q in ('setup','fit','iterations','gradient','fine_gradient','weight_shift',
                   'objective_discrepancy','refined','upper_bound','fine_setup','fine_time','max_grid','avg_grid','parameters','export','out_err')}
                fits.append(dict(m=m,u=u,key=k,n=n,distinct=int(cfg.get('unique',n)),**ft))
        obj=np.stack(blocks)
        for j,k in enumerate(NAMES):
            group=[v for v in fits if v['m']==m and v['key']==k]
            total=[v['fit']+v['setup']for v in group]
            timing.append(dict(m=m,key=k,n=group[0]['n'],distinct=np.mean([v['distinct']for v in group]),
                setup=np.median([v['setup']for v in group]),fit=np.median([v['fit']for v in group]),
                p25=np.quantile(total,.25),p50=np.median(total),p75=np.quantile(total,.75)))
            for r,col in enumerate(metrics):
                a,b,c=ci(obj[:,j,r])
                summary.append(dict(m=m,key=k,metric=col,mean=a,lo=b,hi=c))
                if k==PRIMARY:continue
                x=obj[:,0,r]-obj[:,j,r]
                pairs.append(dict(m=m,key=PRIMARY,other=k,metric=col,primary=int(k in REF and col=='gain'),
                    **compare(x),holm='',holm_sign=''))
        for k in ('H8_clip','RB8_clip'):
            j=NAMES.index(k);i=NAMES.index('C4_clip')
            for r,col in enumerate(metrics):
                x=obj[:,i,r]-obj[:,j,r]
                pairs.append(dict(m=m,key='C4_clip',other=k,metric=col,primary=0,
                    **compare(x),holm='',holm_sign=''))
    assert adjust(pairs)==42
    sn=[dict(r,p=r['sign'])for r in pairs]
    assert adjust(sn)==42
    for x,y in zip(pairs,sn):x['holm_sign']=y['holm']
    for file,data in [('runs',rows),('checks',checks),('fits',fits),('comparison',pairs),('means',summary),('times',timing)]:
        save('duo_challenger_'+file,data)
    for test in ('holm','holm_sign'):
        print(test,'wins/losses',*[sum(x['primary'] and x[test]<.05 and g*x['delta']>0. for x in pairs)for g in (1,-1)])
    print('worst score errors',[(k,max(z[k]for z in checks))for k in ('log','mean1','mean2','prob','mass','base')])
    print('worst fit errors',[(k,max(z[k]for z in fits))for k in ('gradient','fine_gradient','weight_shift','objective_discrepancy','refined','export')])
    for k in NAMES:
        print(k,' '.join('%.7f'%v['mean']for v in summary if v['key']==k and v['metric']=='gain'))
if __name__=='__main__':report()
