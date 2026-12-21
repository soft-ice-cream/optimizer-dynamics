"""Fixed direct comparisons. See results/ends_geo_protocol.md for the design."""
from common import np,save,table,ci,sys,time
from ends_geo_dev import DESIGN,pair,local,shortcut
from ends_audit_study import metrics
from ends_geo_spectral import predict as spectral
from ends_geo_quadrature import predict as implicit
from paired_stats import adjust
from scipy.stats import ttest_1samp,binomtest

METHODS=('layer','local','delta','radius','compressed','implicit')
BCE=(('implicit','local'),('implicit','layer'),('implicit','radius'),
     ('radius','delta'),('delta','local'),('compressed','local'))
AUC=(('implicit','local'),('radius','local'),('delta','local'))

def predict(key,y,m,tau):
    if key=='layer':return shortcut(y,m,tau)
    if key=='local':return local(y,m,tau)
    if key=='delta':return spectral(y,m,tau)
    if key=='radius':return spectral(y,m,tau,radial='smooth')
    if key=='compressed':
        return spectral(y,m,tau,radial='smooth',compress=True,sensor=2,prior_order=7)
    if key=='implicit':
        return implicit(y,m,tau,clock=3,detune=9,prior_order=7)
    raise KeyError(key)

def check():
    rows=[]
    for i in range(len(DESIGN)):
        seed=3004000000+i
        y,r,m,K,c,tau,s=pair(i,seed,n=9)
        q=np.random.default_rng(seed+200).permutation(len(y))
        for key in METHODS:
            f=predict(key,y,m,tau)
            g=predict(key,y[q]*np.array([1.,-1.]),m,tau)
            h=np.r_[predict(key,y[:5],m,tau),predict(key,y[5:],m,tau)]
            a=np.max(abs(f[q]+g));b=np.max(abs(f-h))
            assert max(a,b)<1.e-7
            rows.append(dict(i=i,m=m,K=K,c=c,seed=seed,key=key,antisym=a,repack=b))
    save('ends_geo_check_deploy',rows)
    print('deploy',max(z['antisym']for z in rows),max(z['repack']for z in rows),flush=True)

def batch(i,u,n=512):
    seed=3010000000+100000*i+100*u
    y,r,m,K,c,tau,s=pair(i,seed,n)
    rows=[]
    j=u%len(METHODS)
    for key in METHODS[j:]+METHODS[:j]:
        start=time.perf_counter()
        f=predict(key,y,m,tau)
        elapsed=time.perf_counter()-start
        v=metrics(f,r,s)
        vals=dict(gain=v['gain']*s*s,norm=v['gain'],check=v['check_gain']*s*s,
               auc=.5+v['auc']*s,hard_auc=.5+v['raw_auc']*s,
               brier=v['brier']*s*s/4.,accuracy=.5+v['acc']*s,
               hard_acc=.5+v['raw_acc']*s,peak=v['maxabs'],us=elapsed*1.e6/len(y))
        assert np.isfinite(list(vals.values())).all()
        rows.append(dict(i=i,m=m,K=K,c=c,n=n,u=u,seed=seed,key=key,**vals))
    return rows

def run(start=0):
    if not 0<=start<len(DESIGN):raise ValueError('Bad start index.')
    if start==0:check()
    else:batch(0,60,7)
    for i in range(start,len(DESIGN)):
        t=time.perf_counter()
        rows=[]
        for u in range(24):rows.extend(batch(i,u))
        save(f'ends_geo_test_{i}',rows)
        val=lambda k,h:np.mean([x[h]for x in rows if x['key']==k])
        print(i,*DESIGN[i],round(time.perf_counter()-t,1),
             *[f"{k} {val(k,'gain'):.7f}/{val(k,'auc'):.5f}/{val(k,'us'):.0f}"for k in METHODS],flush=True)
    report()

def report():
    summary=[];pairs=[]
    records=[]
    for i,(m,K,c) in enumerate(DESIGN):
        t=table(f'ends_geo_test_{i}')
        assert len(t)==24*len(METHODS)
        records.extend(t)
        v={}
        for k in METHODS:
            g=sorted([x for x in t if x['key']==k],key=lambda x:int(x['u']))
            assert [int(x['u'])for x in g]==list(range(24))
            assert all((int(x['m']),int(x['K']),float(x['c']),int(x['n']))==(m,K,c,512)for x in g)
            for h in list(g[0])[8:]:
                a=v[k,h]=np.array([float(x[h])for x in g])
                mu,l,u=ci(a)
                summary.append(dict(i=i,m=m,K=K,c=c,key=k,metric=h,mean=mu,lo=l,hi=u,median=np.median(a)))
        for h,family in [('gain',BCE),('auc',AUC)]:
            for key,ref in family:
                d=v[key,h]-v[ref,h]
                mu,l,u=ci(d)
                tval=ttest_1samp(d,0.).pvalue if d.std()>1.e-15 else float(abs(mu)<1.e-15)
                nz=int((d!=0.).sum());wins=int((d>0.).sum())
                sign=binomtest(wins,nz).pvalue if nz else 1.
                pairs.append(dict(i=i,m=m,K=K,c=c,key=key,ref=ref,metric=h,mean=mu,lo=l,hi=u,
                                plus=wins,p=tval,sign=sign,holm='',holm_sign='',primary=1))
    assert len({(x['seed'],x['key'])for x in records})==len(records)
    for h,family in [('gain',BCE),('auc',AUC)]:
        case=[x for x in pairs if x['metric']==h]
        assert adjust(case)==18*len(family)
        sg=[dict(x,p=x['sign'])for x in case]
        assert adjust(sg)==len(case)
        for a,b in zip(case,sg):a.update(holm_sign=b['holm'])
        for key,ref in family:
            group=[x for x in case if (x['key'],x['ref'])==(key,ref)]
            print(h,key,ref,*[sum(x[t]<.05 and q*x['mean']>0 for x in group)
                         for t in ('holm','holm_sign')for q in (1.,-1.)])
    save('ends_geo_estimates',summary)
    save('ends_geo_comparisons',pairs)

if __name__=='__main__':
    {'run':run,'check':check,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
