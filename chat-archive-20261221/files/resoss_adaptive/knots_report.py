"""B experiments. One unit is the entire 512-condition batch.
All losses are computed per deployed model before averaging across initializations.
"""
from knots_data import *
import wavebase_fit as trees
BNETS={'field':'field','real':'real','first':'first','raw':'field_raw'}
BPROBES={'rough','peak','probe'}
B_TREES={'probe':'field_spectrum_12288','tree':'field_slow_12288'}
B_BASES=['n11','n21','n81','field','real','first','raw','tree','slow','rough','peak','probe']
B_OTHER=list(K_METHODS[1:])+['local','kernel']
B_SETTINGS=[('n11',x)for x in ['risk']+B_OTHER]+[('field',x)for x in ['risk']+B_OTHER]+[
  (s,x)for s in ['real','first','raw','tree','slow','n21']for x in ('risk','kernel')]+[
  (s,x)for s in ('rough','peak','probe')for x in ('kernel','extra')]+[('n81','local'),('n21','local')]
B_IDS=['exact']+[s+'_'+x for s,x in B_SETTINGS]
B_TESTS=[(s+'_risk',s+'_'+x)for s in ('n11','field')for x in B_OTHER]+[
   ('field_risk',s+'_risk')for s in ('real','first','raw','tree','slow','n21')]+[
   ('field_risk',s+'_'+x)for s in ('rough','peak','probe')for x in ('kernel','extra')]+[
   ('field_risk','n81_local'),('field_kernel','real_kernel'),('field_kernel','tree_kernel')]
assert len(B_TESTS)==33==len(set(B_TESTS)) and len(set(B_IDS))==len(B_IDS)==41
assert all(v in B_IDS for q in B_TESTS for v in q)
def load_b_models():
    u=assets()
    for s,k in BNETS.items():
        u['net',s]=[load(teach_path(k,12288,j))for j in range(5)]
    u['trees']=trees.models()
    return u
def b_sched(X,C,s,u,j):
    if s in BNETS:
        return teach_assign(teach_inputs(dict(X=X),BNETS[s]),u['net',s][j])
    if s in B_TREES:
        k=B_TREES[s]
        return trees.choose(X,C,k,u['trees'][k])
    return schedule(X,C,s,u)
def n_init(s):return 5 if s in BNETS else 1
def calc_b(a,u):
    pos=a['position'];ref=a['ref'];m=a['err']
    assert ref.shape==(BATCH,2) and m.shape==(BATCH,2,len(OPTIONS),5)
    assert list(a['methods'])==list(OPTIONS) and np.isfinite(m).all()
    assert set(pos.tolist())=={0,1}
    ix=np.arange(BATCH)[:,None];cols=np.arange(2)[None,:]
    schedules={};cnt=[]
    for name in B_BASES:
        z=[]
        for j in range(n_init(name)):
            f=np.column_stack([b_sched(a['X'][:,i],a['C'][:,i],name,u,j)for i in (0,1)])
            assert np.all(LEVELS[f].sum(0)==(int(name[1:])if name in FIX else 21)*BATCH)
            z.append(f)
            cnt.append(dict(policy=name,init=j,**{'M'+str(q):int(n)for q,n in zip(LEVELS,np.bincount(f.ravel(),minlength=5))}))
        schedules[name]=z
    preds=[ref];names=['exact']
    for name,x in B_SETTINGS:
        for f in schedules[name]:
            preds.append(ref+m[ix,cols,OPTIONS.index(x),f])
            names.append(name+'_'+x)
    met=row_metrics(np.stack(preds),pos)
    assert all(np.isfinite(v).all()for v in met.values())
    group=np.array(names);means=[];inits=[]
    for key in B_IDS:
        indices=np.flatnonzero(group==key)
        for j,h in enumerate(indices):
            inits.append(dict(name=key,init=j,**{k:v[h].mean()for k,v in met.items()},
                              worst=met['more'][h].max(),maxpost=met['posterior'][h].max()))
        means.append(dict(name=key,**{k:v[indices].mean()for k,v in met.items()},
                     worst=met['more'][indices].max(),maxpost=met['posterior'][indices].max()))
    return means,inits,cnt
def inference(rows):
    lookup={(a['group'],a['name'],a['r']):a for a in rows}
    assert len(lookup)==len(B_KEYS)*len(B_IDS)*20==len(rows)
    tests=[];aux=[];sep=[];truth=[];means=[]
    for group in ['main']+B_KEYS:
        keys=B_KEYS[:4] if group=='main'else [group]
        def get(key,m):
            return np.array([[lookup[k,key,r][m] for r in range(20)] for k in keys])
        for name in B_IDS:
            a={m:get(name,m)for m in rows[0]if m not in ('name','group','r')}
            means.append(dict(group=group,name=name,**{k:(v.max()if k in ('worst','maxpost')else v.mean()) for k,v in a.items()}))
        for field in ('density','posterior','truth','accuracy'):
            target=field in ('density','posterior')
            pairs=B_TESTS if target else B_TESTS+[('field_risk','exact'),('n11_risk','exact')]
            out=tests if target else aux
            if group!='main':out=sep if target else truth
            for first,second in pairs:
                x=get(first,field).mean(0);y=get(second,field).mean(0)
                out.append(dict(group=group,metric=field,first=first,second=second,mean1=x.mean(),
                         mean2=y.mean(),ratio=x.mean()/y.mean()if y.mean()else 0.,
                         **contrast(y-x if target else x-y)))
    assert list(map(len,[tests,aux,sep,truth]))==[66,70,330,350]
    save('knots_means',means)
    for key,a in [('primary',tests),('secondary',aux),('groups',sep),('truth_groups',truth)]:
        prob(a);save('knots_'+key,a)
    for a in means:
        if a['group']=='main':
            print(a['name'],*[round(float(a[k]),8)for k in ('density','posterior','truth','accuracy','worst')])
def summarize_b():
    u=load_b_models()
    runs=[];starts=[];summary=[];seeds=set()
    for k in B_KEYS:
        for r in range(20):
            a=load(B_file(k,r));s=int(a['seed'])
            assert s==B_seed(k,r)and s not in seeds and str(a['k'])==k and int(a['r'])==r
            seeds.add(s)
            for rows,dst in zip(calc_b(a,u),[runs,starts,summary]):
                dst.extend([dict(group=k,r=r,**row)for row in rows])
        print(k,len(runs),flush=True)
    save('knots_runs',runs);save('knots_starts',starts);save('knots_counts',summary)
    inference(runs)
if __name__=='__main__':summarize_b()
