"""Compare independently redrawn training and paired evaluation batches."""
from retrain_batch import *
from collections import Counter
RECON=['kernel','risk']
def analysis():
    models=[];runs=[];alloc=[];seeds=set()
    for r in range(20):
        u=load(refit_file(r))
        s=int(u.pop('seed'))
        assert s==4290000000+1000*r and set(u)==set(TNETS)
        for k in TRAIN_KEYS:
            a=load(repfile(k,r))
            assert int(a['seed'])==source(k,r)and int(a['seed'])not in seeds
            seeds.add(int(a['seed']))
        for name,b in u.items():
            models.append(dict(r=r,seed=s,net=name,steps=int(b['steps']),warn=int(b['warn']),check=float(b['check'])))
        for k in B_KEYS:
            a=load(B_file(k,r));pos=a['position']
            assert int(a['seed'])==B_seed(k,r)
            names=['exact'];scores=[a['ref']]
            for name,t in TNETS.items():
                j=np.column_stack([teach_assign(teach_inputs({'X':a['X'][:,i]},t),u[name]) for i in (0,1)])
                assert np.all(LEVELS[j].sum(0)==21*BATCH)
                alloc.append(dict(group=k,r=r,name=name,**{f'M{n}':int(m)for n,m in zip(LEVELS,np.bincount(j.ravel(),minlength=5))}))
                for h in RECON:
                    names.append(name+'_'+h)
                    scores.append(a['ref']+a['err'][np.arange(BATCH)[:,None],np.arange(2)[None,:],OPTIONS.index(h),j])
            v=row_metrics(np.stack(scores),pos)
            for i,key in enumerate(names):
                runs.append(dict(group=k,r=r,name=key,**{c:x[i].mean()for c,x in v.items()},
                                 worst=v['more'][i].max(),maxpost=v['posterior'][i].max()))
    assert len(seeds)==120 and len(models)==80 and len(runs)==900
    print('models',len(models),'warnings',sum(a['warn']for a in models),flush=True)
    save('retrain_history',models);save('retrain_runs',runs);save('retrain_alloc',alloc)
    v={(a['group'],a['r'],a['name']):a for a in runs}
    tests=[];truth=[];extra=[];means=[]
    subsets={'main':B_KEYS[:4],**{k:[k]for k in B_KEYS},
             **{'drop_'+k:[g for g in B_KEYS[:4]if g!=k]for k in B_KEYS[:4]}}
    for label,groups in subsets.items():
        def get(key,field):
            return np.array([[v[k,r,key][field]for r in range(20)]for k in groups])
        for key in names:
            a={f:get(key,f)for f in runs[0]if f not in ('group','r','name')}
            means.append(dict(group=label,name=key,**{f:(np.max(x)if f in ('worst','maxpost')else np.mean(x))for f,x in a.items()}))
        for h in RECON:
            for method in ('real','first','raw'):
                for f in ('density','posterior','truth','accuracy'):
                    a='field_'+h;b=method+'_'+h
                    x=get(a,f).mean(0);y=get(b,f).mean(0)
                    less=f in ('density','posterior')
                    row=dict(group=label,first=a,second=b,metric=f,mean1=x.mean(),mean2=y.mean(),
                             ratio=x.mean()/y.mean() if y.mean() else 0.,**contrast(y-x if less else x-y))
                    (extra if label!='main'else tests if less else truth).append(row)
    assert (len(tests),len(truth),len(extra))==(12,12,216)
    for n,a in [('primary',tests),('truth',truth),('sensitivity',extra)]:
        prob(a);save('retrain_'+n,a)
    save('retrain_means',means)
    for a in tests+extra:
        if a['group']=='main' or (a['group']=='drop_B2' and a['metric'] in ('density','posterior') and a['second'].startswith('real')):
            print(a['group'],a['first'],a['second'],a['metric'],a['both'],a['wins'],
                 *[round(float(a[u]),8)for u in ('mean1','mean2','ratio','lo','hi')])
if __name__=='__main__':analysis()
