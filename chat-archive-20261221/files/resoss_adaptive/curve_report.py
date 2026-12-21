"""Deployment approximation on unseen conditions. Aggregate only by independent batch."""
from curve_serve import *
def report():
    models=policies()
    choices=POLICIES+ORDINARY[:-1]
    groups=[];samples=[];pooled=[];separate=[];descriptive=[]
    z={}
    runs=[]
    for i,k in enumerate(EXAM):
        part=[]
        for r in range(20):
            d=row(k,r,BATCH)
            ref=d['ref']
            sat=(d['sat']>4.)
            scores=np.column_stack([expected(d,name,models)-ref for name in choices])
            assert np.isfinite(scores).all()
            for j,name in enumerate(choices):
                v=scores[:,j]
                y=abs(v)
                runs.append(dict(group=k,r=r,policy=name,mae=y.mean(),bias=v.mean(),sq=(v*v).mean(),
                        sat=sat.mean(),sat_err=y[sat].sum()/BATCH,normal_err=y[~sat].sum()/BATCH,
                        max=y.max(),p99=np.quantile(y,.99),above=(y>.01).mean(),bad=(y>.1).mean(),
                        ref=ref.mean(),observed=(ref+v).mean()))
            part.append(scores)
        z[k]=np.stack(part)
    save('curve_runs',runs)
    for k,keys in [('new','QRST'),('boundary','UV')]+[(k,[k])for k in EXAM]:
        v=np.concatenate([z[i]for i in keys],axis=1)
        sat=np.concatenate([np.stack([row(q,r,BATCH)['sat'] for r in range(20)])for q in keys],axis=1)>4.
        j=choices.index(PRIMARY_SCHEDULE)
        abs0=abs(v[:,:,j]).mean(1)
        for l,name in enumerate(choices):
            err=v[:,:,l]
            a=abs(err)
            groups.append(dict(group=k,policy=name,mae=a.mean(),bias=err.mean(),rmse=np.sqrt((err**2).mean()),
              median=np.median(a),p95=np.quantile(a,.95),p99=np.quantile(a,.99),p999=np.quantile(a,.999),
              max=a.max(),above=(a>.01).mean(),bad=(a>.1).mean(),sat=sat.mean(),
              sat_err=a[sat].sum()/a.size,normal_err=a[~sat].sum()/a.size,sat_max=a[sat].max() if sat.any()else 0.,
              ordinary_max=a[~sat].max()))
            if name==PRIMARY_SCHEDULE:continue
            diff=a.mean(1)-abs0
            out=dict(group=k,first=PRIMARY_SCHEDULE,second=name,ratio=abs0.mean()/a.mean(),**contrast(diff),
                     signed=np.mean(v[:,:,j]-err),ref_diff=err.mean())
            (pooled if k=='new'else separate if len(k)==1 else descriptive).append(out)
    assert len(pooled)==15 and len(separate)==90
    save('curve_means',groups);save('curve_boundary',descriptive)
    for rows,key in ((pooled,'curve_primary'),(separate,'curve_groups')):
        adjust(rows)
        for r in rows:r['both']=r['result']if r['result']==r['result_sign']else 0
        print(key,[sum(v['both']==u for v in rows)for u in (1,-1,0)])
        save(key,rows)
    for v in pooled:print(v['second'],'ratio',round(v['ratio'],6),round(v['delta'],8),v['wins'],v['both'])
    for u in groups:
        if u['group']=='new'or u['policy']==PRIMARY_SCHEDULE:
            print(u['group'],u['policy'],*[round(u[k],7)for k in ('mae','bias','p99','max','sat_err','above')])
if __name__=='__main__':report()
