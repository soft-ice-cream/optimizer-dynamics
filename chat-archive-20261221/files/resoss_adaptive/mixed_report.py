"""Paired continuous-design evaluation, including predeclared omission of C2."""
from mixed_data import *
from retrain_batch import refit_file

C_PAIRS=[('field_hybrid',s)for s in
 ('field_uniform','field_risk','field_kernel','field_tilt','field_local',
  'real_hybrid','first_hybrid','raw_hybrid','tree_hybrid','rough_kernel','peak_kernel',
  'probe_kernel','n21_local','n81_local')]+[('field_kernel','real_kernel'),
  ('smallfield_hybrid','smallreal_hybrid'),('smallfield_kernel','smallreal_kernel')]
C_NAMES=list(dict.fromkeys(['exact']+[u for p in C_PAIRS for u in p]))
C_CONTROLS=[('field_hybrid','real_hybrid')]+C_PAIRS[-3:]
assert len(C_PAIRS)==17 and len(C_NAMES)==21
def c_assign(a,models,repeat,policy,init):
    def column(i):
        x=a['X'][:,i];c=a['C'][:,i]
        if policy.startswith('small'):
            tag=policy[5:]
            return teach_assign(teach_inputs({'X':x},tag),repeat[tag])
        return b_sched(x,c,policy,models,init)
    s=np.column_stack([column(i)for i in range(2)])
    assert np.all(LEVELS[s].sum(0)==(int(policy[1:])if policy in FIX else 21)*BATCH)
    return s
def validate(a,k,r):
    assert int(a['seed'])==c_seed(k,r)and int(a['r'])==r and str(a['k'])==k
    assert tuple(a['methods'])==MIXES and a['err'].shape==(BATCH,2,len(MIXES),5)
    d=draw_designs(r)[k]
    for col in ('m','K','tau','nu','heat'):assert float(a[col])==getattr(d,col)
    assert np.isfinite(a['err']).all() and np.isfinite(a['ref']).all()
    return d

def candidate(a,name,s):
    m=a['err'];method=name.split('_')[1]
    if method=='hybrid':
        h=np.where(s==0,MIXES.index('risk'),MIXES.index('uniform'))
    else:h=MIXES.index(method)
    return a['ref']+m[np.arange(BATCH)[:,None],np.arange(2)[None,:],h,s]
def aggregate(rows):
    d={(a['group'],a['r'],a['name']):a for a in rows}
    assert len(d)==len(rows)==len(C_NAMES)*80
    main=[];aux=[];sub=[];extra=[];leave=[];means=[]
    sets={'main':C_KEYS,**{k:[k]for k in C_KEYS},'drop_C2':('C1','C3','C4')}
    for g,groups in sets.items():
        def get(name,field):
            return np.array([[d[k,r,name][field]for r in range(20)]for k in groups])
        for n in C_NAMES:
            a={m:get(n,m) for m in rows[0]if m not in ('group','r','name')}
            means.append(dict(group=g,name=n,**{m:(np.max(q)if m in ('worst','maxpost')else np.mean(q))for m,q in a.items()}))
        for metric in ('density','posterior','truth','accuracy'):
            is_err=metric in ('density','posterior')
            if g=='drop_C2'and not is_err:continue
            tests=C_CONTROLS if g=='drop_C2'else C_PAIRS if is_err else C_PAIRS+[('field_hybrid','exact')]
            dst=leave if g=='drop_C2'else (main if is_err else aux)if g=='main'else (sub if is_err else extra)
            for first,second in tests:
                x=get(first,metric).mean(0);y=get(second,metric).mean(0)
                dst.append(dict(group=g,metric=metric,first=first,second=second,mean1=x.mean(),mean2=y.mean(),
                     ratio=x.mean()/y.mean()if y.mean()else 0.,**contrast(y-x if is_err else x-y)))
    assert list(map(len,[main,aux,sub,extra,leave]))==[34,36,136,144,8]
    save('mixed_means',means)
    for name,a in [('primary',main),('secondary',aux),('groups',sub),('truth_groups',extra),('omission',leave)]:
        prob(a);save('mixed_'+name,a)
    for a in means:
        if a['group']=='main':
            print(a['name'],*[round(float(a[m]),8)for m in ('density','posterior','truth','accuracy','worst')])
def study():
    models=load_b_models()
    rows=[];inits=[];settings=[];alloc=[]
    seeds=set()
    for r in range(20):
        repeat=load(refit_file(r));assert int(repeat['seed'])==4290000000+1000*r
        for k in C_KEYS:
            a=load(c_path(k,r))
            d=validate(a,k,r)
            assert c_seed(k,r)not in seeds
            seeds.add(c_seed(k,r))
            settings.append(dict(group=k,r=r,seed=c_seed(k,r),m=d.m,K=d.K,tau=d.tau,nu=d.nu,
                                 heat=d.heat,sat=(a['peak']>4.).mean()))
            ids=['exact'];scores=[a['ref']]
            cache={}
            for name in C_NAMES[1:]:
                policy=name.split('_')[0]
                for j in range(n_init(policy)):
                    if (policy,j)not in cache:
                        h=c_assign(a,models,repeat,policy,j)
                        cache[policy,j]=h
                        alloc.append(dict(group=k,r=r,policy=policy,init=j,
                             **{f'M{n}':int(v)for n,v in zip(LEVELS,np.bincount(h.ravel(),minlength=5))}))
                    h=cache[policy,j]
                    ids.append(name)
                    scores.append(candidate(a,name,h))
            v=row_metrics(np.stack(scores),a['position'])
            assert all(np.isfinite(x).all()for x in v.values())
            for tag in C_NAMES:
                take=np.flatnonzero(np.array(ids)==tag)
                for j,h in enumerate(take):
                    inits.append(dict(group=k,r=r,name=tag,init=j,**{m:x[h].mean()for m,x in v.items()}))
                rows.append(dict(group=k,r=r,name=tag,**{m:x[take].mean()for m,x in v.items()},
                      worst=v['more'][take].max(),maxpost=v['posterior'][take].max()))
    save('mixed_runs',rows);save('mixed_starts',inits);save('mixed_designs',settings);save('mixed_counts',alloc)
    aggregate(rows)
if __name__=='__main__':study()
