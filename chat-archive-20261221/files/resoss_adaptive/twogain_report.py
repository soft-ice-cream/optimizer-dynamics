"""Independent folds, original observations only. Per-metric t and sign-test families."""
from twogain_fit import *
from paired_stats import adjust
from duo_report import contrast
def check_family(rows,group,metric,count):
    a=[p for p in rows if p['metric']==metric and p['family']==group]
    assert len(a)==count
    for x in a:x['primary']=1
    for dest,src in [('holm','p'),('holm_sign','sign')]:
        b=[dict(x,p=x[src])for x in a]
        assert adjust(b)==count
        for v,z in zip(a,b):v[dest]=z['holm']
        print(metric,group,dest,count,*[sum(v[dest]<.05 and s*v['delta']>0. for v in a)for s in (1,-1)])
def summary():
    runs=[];cost=[];num=[];means=[];pairs=[];tim=[];cov=[]
    for m,u in CASES:
        d=load(score_path(m,u))
        assert list(d['names'])==NAMES and int(d['seed'])==seed(m,u)
        z=d['stat']
        assert abs(z[:,1]**2-np.diag(d['cov'])).max()<1.e-9
        assert abs(z[:,2]-z[:,3]-z[:,4]).max()<1.e-10
        for j,name in enumerate(NAMES):
            a=dict(m=m,u=u,key=name)
            runs.append(dict(**a,**dict(zip(d['metrics'],z[j]))))
            cost.append(dict(**a,**dict(zip(('n','seen','sec','export_or_gr','second','peak','total_scoring','scoring_group'),d['cost'][j]))))
            num.append(dict(**a,**dict(zip(('log','mean1','mean2','prob','parity','maxbase','refined'),d['diag'][j])),
                     **dict(zip(('quadT','quadFull','quadLite','maxorder'),d['order']))))
            k=NAMES.index(MAIN)
            cov.append(dict(**a,paired_se=np.sqrt(max(0.,d['cov'][k,k]+d['cov'][j,j]-2.*d['cov'][k,j])/TEST)))
    extra=[(MAIN,k)for k in NAMES if k not in [MAIN,*REF]and (MAIN,k)not in SECOND]
    for m in (1,2,3):
        for metric in d['metrics']:
            array={}
            for k in NAMES:
                v=[r for r in runs if r['key']==k and r['m']==m]
                v.sort(key=lambda r:r['u'])
                assert [z['u']for z in v]==list(range(R))
                x=np.array([z[metric] for z in v]);array[k]=x
                mu,lo,hi=ci(x)
                means.append(dict(m=m,key=k,metric=metric,mean=mu,lo=lo,hi=hi))
            if metric in ('std','bias'):continue
            sign=1 if metric in ('gain','acc','auc')else -1
            for group,refs in [('fixed',[(MAIN,a)for a in REF]),('further',SECOND),('explore',extra)]:
                active=group!='explore'and metric in ('gain','direction')
                for k,v in refs:
                    x=sign*(array[k]-array[v])
                    pairs.append(dict(m=m,metric=metric,key=k,other=v,family=group,primary=int(active),
                             orientation=sign,**contrast(x)))
    for metric in ('gain','direction'):
        check_family(pairs,'fixed',metric,48)
        check_family(pairs,'further',metric,24)
    for name,rows in [('runs',runs),('means',means),('comparison',pairs),('cost',cost),('checks',num),('paired_errors',cov)]:
        save('twogain_'+name,rows)
    print({k:float(max(v[k]for v in num))for k in ('log','prob','mean1','mean2','quadFull','quadLite','parity')})
if __name__=='__main__':summary()
