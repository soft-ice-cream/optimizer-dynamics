"""Audit compact acoustic results independently of the waveform, SciPy and Torch."""
from rotorx_audit import ensure,exact
from rotorx_core import *
EXPECTED={'P_joint':'P_matched P_unwrapped P_nearest P_separate P_jitter P_frozen_clock P_integrated P_action P_uniform P_joint_only P_joint_solo P_joint_convex P_joint_ridge P_joint_mix P_joint_eb P_joint_scaled A_legacy A_dynamic A_linear A_smooth A_fixed24 source_half proj shared_proj raw jointgru blend selection wide_cv_clip',
          'A_dynamic':'A_legacy A_frozen A_map A_linear A_smooth A_only A_fixed24 A_dynamic_convex A_dynamic_ridge A_dynamic_mix'}
def compare(index,observed,key=()):
    errors=[]
    for k,v in index.items():
        if not np.isfinite(v):
            ensure(np.isnan(v)and np.isnan(float(observed[k])),key,k)
        else:
            errors.append(abs(float(observed[k])-v))
    a=float(max(errors))
    ensure(np.isfinite(a) and a<2.e-11,key,a)
    return a
def resample(values,j,m):
    matrix=np.stack(values)
    n=matrix.shape[1]
    if n<=24:return np.array([exact(row)for row in matrix])
    seed=2313000000+100*j+m
    rng=np.random.default_rng(seed)
    obs=abs(matrix.sum(1))-1.e-11*np.max(abs(matrix),axis=1)
    acc=np.zeros(len(matrix),int)
    # Keep the stream of int8 signs identical while changing blocking and units.
    for _ in range(128):
        signs=2*rng.integers(0,2,(4096,n),dtype=np.int8)-1
        acc+=np.count_nonzero(abs(matrix@signs.astype(float).T)>=obs[:,None],axis=1)
    return (acc+1.)/524289.
def block(d):
    labels,group,n=np.unique(d['ids'],return_inverse=True,return_counts=True)
    group=group.ravel();total=len(labels)
    def summed(x):return np.bincount(group,weights=x.sum(1,dtype=float),minlength=total)
    lengths={'active':d['active'],'energy':d['power'],'complete':d['active']&d['history'][:,None]}
    def estimate(x):
        h=np.stack([np.bincount(group,weights=y,minlength=total)/n for y in x.T])
        v={f'h{a}':b for a,b in zip(HORIZONS,h)}
        v['mean']=h.mean(0)
        for k,w in lengths.items():
            size=summed(w)
            v[k]=summed(w*x)/np.where(size>0.,size,np.nan)
        return v
    return labels,n,estimate
def assess(prefix,j):
    tag='audio_'+prefix
    means=read(tag+'_means');groups=read(tag+'_groups')
    index={(int(r['m']),r['key']):r for r in means}
    labels={(int(r['m']),r['key'],r['group']):r for r in groups}
    errors=[];tests=0
    ensure(len(index)==len(means)and len(labels)==len(groups),tag)
    z={};times=(2,)if prefix=='vibrato'else(2,3,4)
    for m in times:
        d=load(SAVE/f'{tag}{m}.npz')
        ensure(int(d['order'])==m and tuple(d['grid'])==HORIZONS,prefix,m)
        n=len(d['ids']);ensure(len(d['records'])==n==len(set(d['records'])),tag,m)
        ensure(np.isfinite(d['power']).all()and np.min(d['power'])>=0.,tag,m)
        if prefix in ('musiclate','solate'):
            meta=read('audio_material_'+prefix)[m-2]
            ensure(int(meta['usable'])==n and int(meta['groups'])==len(set(d['ids'])),tag,m)
            ensure(int(meta['zero_ref'])==np.count_nonzero(~d['active']),tag,m)
            ensure(int(meta['zero_y'])==np.count_nonzero(d['power']==0.),tag,m)
        g,b,estimate=block(d)
        for s,x in d.items():
            if not s.startswith('risk_'):continue
            k=s[5:];key=(m,k)
            ensure(x.ndim==3 and x.shape[1:]==(n,4) and len(x)in(1,5),tag,key)
            ensure(np.isfinite(x).all()and (x>=0).all(),tag,key)
            ensure(np.all(x[:,~d['active']]==(d['power'][~d['active']]>0.)),tag,key)
            z[key]=v=estimate(x.mean(0,dtype=float))
            r=index.pop(key)
            a=dict(records=n,units=len(g),repeats=len(x),
                   active_ids=np.isfinite(v['active']).sum(),energy_ids=np.isfinite(v['energy']).sum())
            errors.append(compare(dict(a,**{s:np.nanmean(y)for s,y in v.items()}),r,key))
            for i,f in enumerate(g):
                row=labels.pop((m,k,str(f)))
                errors.append(compare(dict(records=b[i],**{s:y[i]for s,y in v.items()}),row,key))
    ensure(not index and not labels,tag)
    if j<2:
        for main,controls in EXPECTED.items():
            rows=read(tag+'_'+main+'_comparisons')
            idx={(int(row['m']),row['other']):row for row in rows}
            ensure(len(rows)==len(idx)==3*len(controls.split()),tag,main)
            pvals=[]
            for m in times:
                a=z[m,main]
                names=controls.split()
                delta=[z[m,k]['mean']-a['mean']for k in names]
                p=resample(delta,j,m)
                for k,h,q in zip(names,delta,p):
                    row=idx.pop((m,k));ensure(row['key']==main,tag,main,k)
                    r=z[m,k]
                    a0=dict(mean=a['mean'].mean(),alt=r['mean'].mean(),p=q,delta=h.mean(),
                            groups=len(h),wins=np.count_nonzero(h>0.))
                    errors.append(compare(dict(a0,**{s:np.nanmean(r[s]-a[s])for s in ('active','energy','complete')}),row,(m,k)))
                    pvals.append((q,float(row['holm'])))
            ensure(not idx,tag,main)
            p,q=np.transpose(sorted(pvals))
            adj=np.minimum(1.,np.maximum.accumulate(p*np.arange(len(p),0,-1)))
            errors.append(np.max(abs(adj-q)));tests+=len(rows)
    high=max(errors)
    ensure(high<2.e-11,tag,high)
    print(tag,len(means),len(groups),tests,f'{high:.3g}',flush=True)
    return dict(source=prefix,means=len(means),groups=len(groups),comparisons=tests,maximum=high)
if __name__=='__main__':
    rows=[assess(prefix,j)for j,prefix in enumerate(('musiclate','solate','sol','electronic','synthetic','revisited','vibrato'))]
    write('audio_audit',rows)
    print('PASS',sum(r['means']for r in rows),sum(r['comparisons']for r in rows))
