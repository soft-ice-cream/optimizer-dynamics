"""Joint truth, directional log loss, independent challenges and sensitivity metrics."""
from duo_fit import *
from paired_stats import adjust
from scipy.stats import binomtest,ttest_1samp
EXTERNAL=('C4','H8','RB8','NSF','RQ','analytic')
EXT_EXTRA=('C4_clip','H8_clip','RB8_clip')
def contrast(x):
    mid,lo,hi=ci(x)
    wins=(x>0.).sum();nz=(x!=0.).sum()
    return dict(delta=mid,lo=lo,hi=hi,plus=wins,nz=nz,p=ttest_1samp(x,0.).pvalue if x.std()>1.e-14 else float(abs(mid)<1.e-14),
                sign=binomtest(wins,nz).pvalue if nz else 1.,holm='',holm_sign='')
def family(pairs,k):
    for metric in ('gain','direction'):
        for ids in ('primary','extra_family'):
            a=[r for r in pairs if r['metric']==metric and r[ids]]
            if ids=='primary':assert len(a)==k
            if not a:continue
            adjust(a,field=ids)
            b=[dict(x,p=x['sign'])for x in a]
            adjust(b,field=ids)
            for x,y in zip(a,b):x['holm_sign']=y['holm']
            for field in ('holm','holm_sign'):
                print(metric,ids,field,len(a),*[sum(z[field]<.05 and s*z['delta']>0. for z in a)for s in (1,-1)])
def array(rows,m,k,metric):
    q=[v for v in rows if int(v['m'])==m and v['key']==k]
    q.sort(key=lambda row:int(row['u']))
    assert [int(v['u'])for v in q]==list(range(R)),(k,m)
    return np.asarray([float(v[metric])for v in q])
def comparisons(rows,other,refs,extras,metrics):
    pairs=[]
    for m in (1,2,3):
        for metric in metrics:
            v=array(rows,m,MAIN,metric)
            for k in other[0]:
                alt=array(other[1],m,k,metric)
                sg=1 if metric in ('gain','acc','auc')else -1
                x=sg*(v-alt)
                pairs.append(dict(m=m,key=MAIN,other=k,metric=metric,orientation=sg,**contrast(x),
                                primary=int(k in refs and metric in ('gain','direction')),
                                extra_family=int(k in extras and metric in ('gain','direction'))))
    return pairs
def report():
    rows=[];chk=[];aux=[];means=[]
    for m,u in CASES:
        d=load(result(m,u))
        assert list(d['names'])==NAMES and int(d['seed'])==seed(m,u)
        assert np.max(abs(d['stat'][:,1]**2-np.diag(d['cov'])))<1.e-9
        assert np.max(abs(d['stat'][:,2]-d['stat'][:,3]-d['stat'][:,4]))<1.e-12
        sec=d['second']
        aux.append(dict(m=m,u=u,nclip=int(d['clipped']),peak=int(d['peak']),hmax=float(d['upper']),
                        score=sec[0],heat=sec[1],raw=sec[2],order=int(d['order']),refined_n=len(d['rows'])))
        for j,k in enumerate(NAMES):
            rows.append(dict(m=m,u=u,key=k,**dict(zip(d['metrics'],d['stat'][j]))))
            chk.append(dict(m=m,u=u,key=k,**dict(zip(('seconds','seen','export','M2'),d['cost'][j])),
                       **dict(zip(('log_density','theta_1','theta_2','prob'),d['refined'][j])),
                       parity=d['parity'][j]))
    for m in (1,2,3):
        for metric in d['metrics']:
            for k in NAMES:
                q=array(rows,m,k,metric)
                mid,lo,hi=ci(q)
                means.append(dict(m=m,key=k,metric=metric,mean=mid,lo=lo,hi=hi))
    pairs=comparisons(rows,([k for k in NAMES if k!=MAIN],rows),REF,[],('gain','direction','mse','contrast','common','brier','acc','auc'))
    family(pairs,45)
    for n,v in [('runs',rows),('means',means),('comparison',pairs),('numerics',chk),('mechanism',aux)]:save('duo_'+n,v)
    print('issues',[(k,max(float(r[k])for r in chk))for k in ('export','log_density','theta_1','theta_2','prob','parity')])
def external():
    rows=table('duo_runs')
    extra=table('duo_challenger_runs')
    p=comparisons(rows,([*EXTERNAL,*EXT_EXTRA],extra),EXTERNAL,EXT_EXTRA,
                  ('gain','direction','mse','contrast','common','brier','acc','auc'))
    family(p,18)
    save('duo_external_comparison',p)
if __name__=='__main__':{'summary':report,'external':external}[sys.argv[1]]()
