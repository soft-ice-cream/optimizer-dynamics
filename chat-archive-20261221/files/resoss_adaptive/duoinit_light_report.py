"""Paired diagnostics for fixed-readout score efficiency. No neural model claims."""
from duoinit_light_study import TAU,REPS,N,CASES,METHODS,seed
from duoinit_report import paired,holm,fieller
from common import table,save,np
def report(total=2):
    raw=[row for w in range(total)for row in table(f'duoinit_light_study_{w}')]
    lookup={(int(z['m']),int(z['i']),int(z['u'])):z for z in raw}
    assert len(raw)==len(lookup)==len(CASES) and set(lookup)==set(CASES)
    for c,row in lookup.items():
        assert int(row['seed'])==seed(*c) and int(row['n'])==N
        assert all(np.isfinite(float(x))for x in row.values())
    compare=[];means=[];probes=[];budget=[]
    labels=('score','target','teacher_res','natural','variance','gap')
    for i,tau in enumerate(TAU):
        for m in (1,2,3):
            info=dict(m=m,i=i,tau=tau)
            def get(k):
                return np.asarray([float(lookup[m,i,u][k])for u in range(REPS)])
            for metric in labels:
                for name in METHODS:
                    x=get(metric+'_'+name)
                    means.append(dict(**info,metric=metric,name=name,avg=x.mean(),low=np.min(x),high=np.max(x)))
                if metric=='gap':continue
                for other in ('full','fc','centered','light_joint','light_fc','light_noclock','full0'):
                    a=get(metric+'_'+other)
                    b=get(metric+'_light')
                    l,r=fieller(a,b)
                    compare.append(dict(**info,other=other,metric=metric,ratio=b.mean()/a.mean(),ratio_lo=l,ratio_hi=r,**paired(a-b)))
            for k in raw[0]:
                if k.startswith('probe_'):probes.append(dict(**info,probe=k[6:],**paired(get(k))))
            # Each time is the sum across eight batches of a 2048-record block.
            common=get('time_draw')+get('time_law_gate')+get('time_label')+get('time_readout')
            times={'full':get('time_full'),'light':get('time_light'),'fc':get('time_old')}
            t_fast=times['light']
            for other in ('full','fc'):
                va=get('variance_'+other)
                vb=get('variance_light')
                ta=times[other]
                a=va*(common+ta)
                b=vb*(common+t_fast)
                point={k:np.median(v)for k,v in dict(t_light=t_fast,t_other=ta,common=common,speed=ta/t_fast,
                           total_speed=(common+ta)/(common+t_fast)).items()}
                l,r=fieller(a,b)
                delta=vb.mean()-va.mean()
                breakeven=(a.mean()-b.mean())/delta if delta>0. and a.mean()>b.mean() else ''
                budget.append(dict(**info,other=other,**point,var_ratio=vb.mean()/va.mean(),
                      product_ratio=b.mean()/a.mean(),ratio_lo=l,ratio_hi=r,extra_per_2048=breakeven,**paired(a-b)))
    for rows in (compare,probes,budget):
        holm(rows);holm(rows,'sign','holm_sign')
    for k,d in [('comparisons',compare),('means',means),('probes',probes),('budget',budget)]:
        save('duoinit_light_'+k,d)
    print('Weak checks',len(probes),'reject',sum(r['holm']<.05 for r in probes))
    for key in ('variance','target','score'):
        for other in ('full','fc','centered','light_joint','light_fc','light_noclock'):
            t=[v for v in compare if v['metric']==key and v['other']==other]
            print(key,other,'ratio',min(v['ratio']for v in t),max(v['ratio']for v in t),
                  'W/L',*[sum(v['holm']<.05 and sg*v['mean']>0. for v in t)for sg in (1,-1)])
    for other in ('full','fc'):
        t=[r for r in budget if r['other']==other]
        print('Budget',other,'W/L',*[sum(v['holm']<.05 and sg*v['mean']>0. for v in t)for sg in (1,-1)])
        for k in ('speed','total_speed','var_ratio','product_ratio'):
            print(k,min(v[k]for v in t),max(v[k]for v in t))
if __name__=='__main__':report()
