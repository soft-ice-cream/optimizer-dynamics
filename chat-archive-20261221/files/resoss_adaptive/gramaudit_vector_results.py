"""Independent seed accounting and fixed-family paired statistics."""
from common import np,save,table
from gramaudit_vector_fit import (CASES,LABELS,METHODS,REF,MAIN,PILOT,TRAIN,
                                  SMALL,TEST,REPS,FEATURES)
from gramaudit_sigma_results import describe,holm


def load():
    groups={}
    for worker in (0,1):
        rows=table('gramaudit_vector_fit_'+str(worker))
        assert len(rows)==len(CASES)*(REPS//2)*len(FEATURES)*2
        for r in rows:
            i,j,n=int(r['i']),int(r['rep']),int(r['n'])
            key=i,r['feature'],n,j
            assert (int(r['K']),int(r['m']),float(r['la']))==CASES[i]
            assert int(r['test'])==TEST and int(r['seed'])==MAIN+3200*i+95*j
            assert j%2==worker and n in (SMALL,TRAIN) and 0<=j<REPS
            assert r['feature']in FEATURES and key not in groups
            assert max(float(r[k])for k in ('fit_diff','direct_diff'))<1.e-9
            groups[key]=r
    seen=set()
    for i in range(len(CASES)):
        base=PILOT+80*i
        dev={base+q for q in (0,1,10,11,20,21,22,70)}
        assert not dev&seen and max(dev)<MAIN
        seen|=dev
        for j in range(REPS):
            s=MAIN+3200*i+95*j
            seeds={s+q for q in (0,1,10,11,70)}
            assert not seeds&seen and max(seeds)<3187870000
            seen|=seeds
            v=[groups[(i,f,n,j)]for f in FEATURES for n in (SMALL,TRAIN)]
            for k in v[0]:
                if k.startswith(('error_','max_','outside_')) or k in ('raw_prior','raw_strong'):
                    assert len({r[k]for r in v})==1,(i,j,k)
    return groups


def build(col,row,metric,a,b,family,meta):
    if metric=='risk':
        dx=col('raw_'+b)-col('raw_'+a)
        dz=col('clip_'+b)-col('clip_'+a)
        d=dx if b in REF else col('cv_'+b)-col('cv_'+a)
        den=row['raw_'+b]
    else:
        d=col(metric+'_'+b)-col(metric+'_'+a)
        dx=dz=d
        den=row[metric+'_'+b]
    est=describe(d)
    direct=describe(dx)
    clip=describe(dz)
    return dict(**meta,metric=metric,method=a,baseline=b,family=family,
                **est,relative=d.mean()/den,direct=direct['gain'],direct_se=direct['se'],
                direct_t=direct['p_t'],direct_sign=direct['p_sign'],
                direct_wins=direct['wins'],direct_losses=direct['losses'],
                direct_relative=dx.mean()/den,clip=clip['gain'],clip_se=clip['se'])


def summary():
    data=load()
    means=[]
    tests=[]
    target=dict(error=tuple(u for u in LABELS if u not in ('H3','dense')),
                var=tuple(u for u in METHODS if u!='H3'),
                risk=tuple(u for u in METHODS+REF if u!='H3'))
    for i,(K,m,la)in enumerate(CASES):
        for f in FEATURES:
            for n in (SMALL,TRAIN):
                meta=dict(i=i,K=K,m=m,la=la,feature=f,n=n,reps=REPS,test=TEST)
                v=[data[(i,f,n,j)]for j in range(REPS)]
                col=lambda k:np.array([float(r[k])for r in v])
                row=dict(meta)
                for k in v[0]:
                    if k in meta or k in ('rep','seed'):continue
                    z=col(k)
                    assert np.isfinite(z).all()
                    row[k]=z.mean()
                    row[k+'_se']=z.std(ddof=1)/np.sqrt(REPS)
                    if k.startswith('max_')or k.endswith('_diff'):
                        row[k+'_maximum']=z.max()
                means.append(row)
                for metric,bases in target.items():
                    if metric=='error'and (n!=TRAIN or f!='channels'):continue
                    for b in bases:
                        fam='main'if b=='triangle' and n==TRAIN else 'other'
                        tests.append(build(col,row,metric,'H3',b,fam,meta))
                    tests.append(build(col,row,metric,'frame6','tensor9','explore',meta))
    totals=[]
    for metric in target:
        sizes={'main':18 if metric=='error'else 36,
               'explore':18 if metric=='error'else 72}
        sizes['other']=sizes['explore']*len(target[metric])-sizes['main']
        for fam,count in sizes.items():
            h=[r for r in tests if r['metric']==metric and r['family']==fam]
            assert len(h)==count,(fam,metric,len(h),count)
            for k in ('p_t','p_sign','direct_t','direct_sign'):holm(h,k)
            for b in sorted({r['baseline']for r in h}):
                for n in (SMALL,TRAIN):
                    x=[r for r in h if r['baseline']==b and r['n']==n]
                    if not x:continue
                    col=lambda k:np.array([r[k] for r in x])
                    rel=col('relative')
                    out=dict(metric=metric,family=fam,method=x[0]['method'],baseline=b,n=n,
                             comparisons=len(x),low=rel.min(),median=np.median(rel),high=rel.max())
                    for pre,src,gain in (('','p_','gain'),('direct_','direct_','direct')):
                        good=col(gain)>0.
                        wins=col(pre+'wins')>col(pre+'losses')
                        loses=col(pre+'wins')<col(pre+'losses')
                        t=col(src+'t_holm')<.05
                        s=col(src+'sign_holm')<.05
                        for z,flag in (('t_better',t&good),('t_worse',t&~good),
                                       ('s_better',s&wins),('s_worse',s&loses),
                                       ('both_better',s&t&wins&good),('both_worse',s&t&loses&~good)):
                            out[pre+z]=int(flag.sum())
                    totals.append(out)
                    if fam=='main':print(out,flush=True)
    save('gramaudit_vector_means',means)
    save('gramaudit_vector_tests',tests)
    save('gramaudit_vector_totals',totals)


if __name__=='__main__':summary()
