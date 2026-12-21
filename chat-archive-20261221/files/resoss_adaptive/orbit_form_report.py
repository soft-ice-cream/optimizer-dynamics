"""Check per-endpoint scores and compare using the independent refit as a unit."""
from orbit_form import *
from markov_report import contrast,adjust
def names():
    return ['anchor']+[tag(n,v)for n in BUDGET for v in (['analytic']+ALL)]
def audit(k,r):
    h=load(results(k,r));m=load(model(k,r))
    train=table(f'orbitform_train_{k}_{r:02d}')
    s=seed(k,r)
    assert int(m['seed'])==int(h['seed'])==s
    K=names();p=len(K)
    assert len(K)==17 and list(h['keys'])==K and len(train)==12
    for u in train:
        n=int(u['n']);key=u['key'];q=m[key]
        assert int(u['s'])==s and int(q['seed'])==s+30000 and float(u['export'])<.0002
        assert config(n)[key.split('_',1)[1]]==(int(q['steps']),float(q['alpha']),float(q['shrink']),float(q['variation']))
    fields=['ll','binary','acc','brier','raw','altbase']
    a={}
    for u in fields:
        assert h[u].shape==(64,p) and np.isfinite(h[u]).all()
        a[u]=h[u].mean(0)
    for u in ('acc','brier'):assert h[u].min()>=0. and h[u].max()<=1.
    assert h['binary'].max()<=np.log(2.)+1.e-11
    q=h['change'].astype(float);v=h['local'].astype(float)
    assert q.shape==v.shape==(4096,2,p)
    err=max(abs(z.mean((0,1))-(a[key]-a[key][0])).max()for z,key in ((q,'ll'),(v,'binary')))
    assert err<2.e-7
    sat=h['peak']>4.
    stats=[]
    for i,key in enumerate(K):
        row=dict(group=k,r=r,key=key,seed=s,**{x:y[i]for x,y in a.items()},
                 gain=a['ll'][i]-a['ll'][0],disc=a['binary'][i]-a['binary'][0],acc_delta=a['acc'][i]-a['acc'][0],
                 unsat=q[:,:,i][~sat].mean(),ds_unsat=v[:,:,i][~sat].mean(),sat=sat.mean(),
                 sat_contrib=q[:,:,i][sat].sum()/sat.size,sat_disc=v[:,:,i][sat].sum()/sat.size,
                 pos=h['pos'][i],neg=h['neg'][i],check=err,elapsed=float(h['seconds']),
                 alt_elapsed=float(h['alt_seconds']),keep=h['keep'][0],alt_keep=h['keep'][1])
        for d0 in (0,1):
            for step in (.1,.2):
                mask=(h['dimension']==d0)&(h['step']==step)
                row['disc_'+str(d0+1)+'_'+str(int(step*10))]=v[mask,:,i].mean()
        stats.append(row)
    return stats,train
def comparisons(n):
    a=tag(n,MAIN)
    for key in RIVALS:yield a,tag(n,key),key
    if n==2048:
        for key in ('plain','shared','ridge'):yield a,tag(8192,key),key+'4'
def report():
    runs=[];fit=[];stats=[];displays=[];seeds=set()
    for k,r in CASES:
        u,g=audit(k,r)
        runs.extend(u);fit.extend(g)
        for s in (seed(k,r),seed(k,r)+15000,seed(k,r)+26000,seed(k,r)+30000):
            assert s not in seeds
            seeds.add(s)
    save('orbitform_runs',runs);save('orbitform_training',fit)
    tests={'marginal':[],'binary':[]}
    for k in 'ABCD':
        z={}
        for key in names():
            a=[u for u in runs if u['group']==k and u['key']==key]
            assert [int(q['r'])for q in a]==list(range(20))
            v={q:np.array([r[q]for r in a])for q in a[0]if q not in ('group','r','key','seed')}
            z[key]=v
            row=dict(group=k,key=key,**{h:r.mean()for h,r in v.items()})
            for f in ('gain','disc','acc_delta'):
                _,lo,hi=ci(v[f]);row[f+'_lo']=lo;row[f+'_hi']=hi
            row.update(num=max(v['pos'].max(),v['neg'].max()))
            stats.append(row)
        for n in BUDGET:
            for A,B,key in comparisons(n):
                first=z[A];second=z[B]
                delta=lambda a:first[a]-second[a]
                for f,t,g,h in [('marginal','ll','raw','unsat'),('binary','binary','altbase','ds_unsat')]:
                    shift=delta(t)
                    tests[f].append(dict(group=k,n=n,first=A,second=B,baseline=key,**contrast(shift),
                       raw_delta=delta(g).mean(),unsat=delta(h).mean(),acc=delta('acc').mean(),brier=-delta('brier').mean()))
    save('orbitform_means',stats)
    for family,q in tests.items():
        assert len(q)==76
        adjust(q)
        for row in q:row['both']=row['result']if row['result']==row['result_sign']else 0
        save('orbitform_'+family,q)
        print(family, {j:sum(w['both']==j for w in q)for j in (-1,0,1)})
        for key in dict.fromkeys(u['baseline']for u in q):
            v=[u for u in q if u['baseline']==key]
            print(key,[w['both']for w in v],*['%.4g'%(u['delta']*1000)for u in v])
    print('max',max(q['pos']for q in runs),max(q['neg']for q in runs))
if __name__=='__main__':report()
