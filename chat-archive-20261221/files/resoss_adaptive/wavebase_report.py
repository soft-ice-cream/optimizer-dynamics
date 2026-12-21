"""Post-hoc five-tier controls. Scores only frozen policies on existing test records."""
import wavebase_fit as f
from wavebase_fit import w,np

REFS=['slow','spectrum','peak','n21','first']
ALL=f.POLICIES+REFS
SIZES=[512,12288]
KINDS=('local','kernel')

def freeze():
    b=f.models()
    z=w.table('wavebase_selected')
    assert [x['name']for x in z]==f.POLICIES
    assert all(float(b[x['name']]['power'])==float(x['power'])for x in z)
    return b,w.assets()

def assign(X,C,b,m):
    j={name:f.choose(X,C,name,b[name])for name in f.POLICIES}
    j.update({s:w.schedule(X,C,s,m)for s in REFS})
    assert list(j)==ALL and all(w.LEVELS[i].sum()==10752 for i in j.values())
    return np.stack(list(j.values()))

def compare(group,kind,metric,name,ref,x,y):
    assert x.shape==y.shape==(20,) and np.isfinite(x).all() and np.isfinite(y).all()
    return dict(group=group,kind=kind,metric=metric,first=name,second=ref,
                mean1=x.mean(),mean2=y.mean(),**w.contrast((x-y)*(1 if metric in ['truth','accuracy'] else -1)))

def tests(rows,stem):
    w.prob(rows)
    w.save('wavebase_'+stem,rows)

def summary_count(j):
    hits=np.bincount(j.ravel(),minlength=5)
    assert hits@w.LEVELS==21*j.size
    return {f'M{n}':a for n,a in zip(w.LEVELS,hits)}

def teacher_means():
    vals={(n,k):np.full((4,20,5),np.nan)for n in SIZES for k in ('field','real')}
    for row in w.table('curve_teach_runs'):
        key=(int(row['n']),row['tag'])
        if key not in vals:continue
        idx=('WXYZ'.index(row['group']),int(row['r']),int(row['j']))
        assert np.isnan(vals[key][idx])
        vals[key][idx]=float(row['mae'])
    for row in w.table('curve_teach_means'):
        key=(int(row['n']),row['tag'])
        if key in vals and row['group']=='new':
            assert abs(vals[key].mean()-float(row['mae']))<1.e-14
    assert all(np.isfinite(u).all() for u in vals.values())
    return {key:u.mean((0,2)) for key,u in vals.items()}

def eval_w(b,m):
    held='WXYZ'
    many=[]
    rows=[]
    means=[]
    for k in held:
        stack=[]
        for r in range(20):
            a=w.load(w.hold_file(k,r))
            assert int(a['seed'])==w.newseed(k,r) and str(a['k'])==k and int(a['r'])==r
            j=assign(a['X'],a['C'],b,m)
            x=abs(a['error'][np.arange(512),j])
            assert np.isfinite(x).all() and x.shape==(len(ALL),512)
            stack.append(x)
            for i,name in enumerate(ALL):
                rows.append(dict(group=k,r=r,name=name,density=x[i].mean(),maximum=x[i].max(),
                                 severe=(x[i]>.01).mean(),**summary_count(j[i])))
        many.append(np.stack(stack))
        print('verified',k,flush=True)
    data=np.stack(many)
    v=np.concatenate(many,axis=-1)
    for g,z in zip(['main']+list(held),[v]+many):
        for i,name in enumerate(ALL):
            a=z[:,i]
            means.append(dict(group=g,name=name,density=a.mean(),rmse=np.mean(a*a)**.5,
                p99=np.quantile(a,.99),p999=np.quantile(a,.999),maximum=a.max(),
                above001=(a>.001).mean(),severe=(a>.01).mean(),above1=(a>.1).mean()))
    reference={r['tag']:float(r['mae'])for r in w.table('curve_teach_means')
               if r['n']=='12288' and r['group']=='new'}
    z=data.mean((0,3))
    for name in ['n21','peak']:
        assert abs(z[:,ALL.index(name)].mean()-reference[name])<1.e-14
    a=[]
    alt=[]
    teacher=teacher_means()
    for i,name in enumerate(f.POLICIES):
        a.append(compare('WXYZ','local','density',name,'slow',z[:,i],z[:,ALL.index('slow')]))
        if name in f.NAMES:
            lab,feature,n=f.NAMES[name]
            alt.append(compare('WXYZ','local','density',name,'mlp_'+lab+'_'+str(n),
                                z[:,i],teacher[n,lab]))
    assert len(a)==9 and len(alt)==8 and len(rows)==80*len(ALL)
    tests(a,'w_test')
    tests(alt,'w_matched')
    w.save('wavebase_w_means',means)
    w.save('wavebase_w_runs',rows)

def eval_a(b,m):
    paths=[w.wave_path(k,r)for k in w.A_KEYS for r in range(20)]
    if not len(paths)==100 or not all(p.is_file()for p in paths):
        raise RuntimeError('Need all 100 wave files')
    metrics=['density','posterior','truth','accuracy','changed','bias','severe','more']
    names=['exact']+[s+'_'+k for k in KINDS for s in ALL]
    rows=[]
    counts=[]
    many={key:[]for key in metrics}
    seeds=set()
    for k in w.A_KEYS:
        for r in range(20):
            a=w.load(w.wave_path(k,r))
            pos=w.wcvalues(a)
            s=int(a['seed'])
            assert s==w.new_seed(k,r) and s not in seeds and str(a['k'])==k and int(a['r'])==r
            assert np.array_equal(np.random.default_rng(s+2).integers(2,size=512),pos)
            seeds.add(s)
            js=np.stack([assign(a['X'][:,col],a['C'][:,col],b,m)for col in (0,1)],-1)
            assert js.shape==(len(ALL),512,2) and np.all(w.LEVELS[js].sum(1)==10752)
            for i,name in enumerate(ALL):
                counts.append(dict(group=k,r=r,name=name,**summary_count(js[i])))
            rr=np.arange(512)[:,None]
            column=np.arange(2)[None,:]
            scores=[a['ref']]
            for kind in KINDS:
                d=a['err'][rr,column,w.SPLITS.index(kind),js]
                scores.extend(a['ref']+d)
            scores=np.stack(scores)
            assert scores.shape==(len(names),512,2)
            v=w.row_metrics(scores,pos)
            for key in metrics:
                assert np.isfinite(v[key]).all() and v[key].shape==(len(names),512)
                many[key].append(v[key])
            for i,name in enumerate(names):
                rows.append(dict(group=k,r=r,name=name,**{key:v[key][i].mean() for key in metrics},
                                 worst=v['more'][i].max(),maxpost=v['posterior'][i].max()))
        print('verified',k,flush=True)
    z={key:np.stack(v).reshape(5,20,len(names),512)for key,v in many.items()}
    means=[]
    for g in ['main']+w.A_KEYS:
        indices=range(4) if g=='main' else [w.A_KEYS.index(g)]
        batch={key:np.concatenate([v[h]for h in indices],axis=2)for key,v in z.items()}
        for i,name in enumerate(names):
            means.append(dict(group=g,name=name,**{key:batch[key][:,i].mean()for key in metrics},
                      p99max=np.quantile(batch['more'][:,i],.99),p99post=np.quantile(batch['posterior'][:,i],.99),
                      worst=batch['more'][:,i].max(),maxpost=batch['posterior'][:,i].max()))
        if g not in ('main','A5'):continue
        primary=[]
        secondary=[]
        for metric in ['density','posterior','truth','accuracy']:
            a=batch[metric].mean(-1)
            for kind in KINDS:
                ref='slow_'+kind
                for method in f.POLICIES:
                    name=method+'_'+kind
                    row=compare(g,kind,metric,name,ref,a[:,names.index(name)],a[:,names.index(ref)])
                    (primary if metric in ['density','posterior'] else secondary).append(row)
        assert len(primary)==36 and len(secondary)==36
        tests(primary,'a_'+g)
        tests(secondary,'a_'+g+'_truth')
    assert len(means)==len(names)*6 and len(rows)==len(names)*100
    w.save('wavebase_a_counts',counts)
    w.save('wavebase_a_means',means)
    w.save('wavebase_a_runs',rows)
    if (w.ROOT/'wave_means.csv').exists():
        ref={(r['group'],r['name']):r for r in w.table('wave_means')}
        verified=0
        for row in means:
            key=(row['group'],row['name'])
            if key not in ref:continue
            for metric in metrics+['p99max','p99post','worst','maxpost']:
                assert abs(row[metric]-float(ref[key][metric]))<1.e-12
            verified+=1
        assert verified==6*(2*len(REFS)+1)
        print('matching wave references',verified,flush=True)

if __name__=='__main__':
    models,reference=freeze()
    eval_w(models,reference)
    eval_a(models,reference)
