"""Acoustic comparisons, resampled only at the instrument level."""
from rotorx_report import confidence,exact,holm,axes
from rotorx_core import *
P_CONTROLS=tuple('P_'+k for k in ('matched','unwrapped','nearest','separate','jitter','frozen_clock','integrated','action','uniform','joint_only'))+tuple('P_joint_'+k for k in ('solo','convex','ridge','mix','eb','scaled'))+(
 'A_legacy','A_dynamic','A_linear','A_smooth','A_fixed24','source_half','proj','shared_proj',
 'raw','jointgru','blend','selection','wide_cv_clip')
A_CONTROLS=tuple('A_'+k for k in ('legacy','frozen','map','linear','smooth','only','fixed24',
                                  'dynamic_convex','dynamic_ridge','dynamic_mix'))
assert len(P_CONTROLS)==29 and len(A_CONTROLS)==10
PAIRED={'P_joint':P_CONTROLS,'A_dynamic':A_CONTROLS}
LATE=('musiclate','solate')
OLD=('sol','electronic','synthetic','revisited','vibrato')
def material(prefix,m):return load(SAVE/f'audio_{prefix}{m}.npz')
def flip(matrix,seed,total=524288):
    if matrix.shape[0]<=24:return np.array([exact(v)for v in matrix.T])
    scale=np.max(abs(matrix),axis=0)
    v=matrix/np.where(scale>0.,scale,1.)
    thr=abs(v.sum(0))-1.e-11
    count=np.zeros(v.shape[1],dtype=int)
    rng=np.random.default_rng(seed)
    for sl in parts(total,8192):
        signs=2.*rng.integers(2,size=(sl.stop-sl.start,len(v)),dtype=np.int8)-1.
        count+=(abs(signs@v)>=thr).sum(0)
    return (count+1.)/(total+1.)
def units(d,p):
    groups,j=np.unique(d['ids'],return_inverse=True)
    n=np.bincount(j)
    def sums(values):
        z=np.zeros(len(groups))
        np.add.at(z,j,values.sum(1))
        return z
    w=d['power'];active=d['active'];full=d['history'][:,None]&active
    result={'mean':sums(p)/(n*p.shape[1])}
    for name,u in [('active',active),('energy',w),('complete',full)]:
        size=sums(u);keep=size>0.
        result[name]=np.where(keep,sums(p*u)/np.where(keep,size,1.),np.nan)
    for k in range(4):result['h'+str(HORIZONS[k])]=np.bincount(j,weights=p[:,k])/n
    return groups,n,result
def report(prefix):
    means=[];group_rows=[];strata=[];weights=[]
    comparisons={main:[]for main in PAIRED}
    for m in ((2,)if prefix=='vibrato'else (2,3,4)):
        d=material(prefix,m);stats={};n0=len(d['records'])
        assert n0==len(set(d['records']))and int(d['order'])==m and np.array_equal(d['grid'],HORIZONS)
        for k,x in d.items():
            if k.startswith('mass_'):
                group,n,z=units(d,x.astype(float))
                weights.append(dict(m=m,key=k[5:],mean=z['mean'].mean(),active=np.nanmean(z['active']),
                    energy=np.nanmean(z['energy'])))
            if not k.startswith('risk_'):continue
            name=k[5:]
            assert x.shape[1:]==(n0,4)and np.isfinite(x).all()
            assert np.all(x[:,~d['active']]==(d['power'][~d['active']]>0.))
            g,n,u=units(d,x.mean(0,dtype=float))
            stats[name]=u
            seeds=np.array([units(d,p.astype(float))[2]['mean'].mean()for p in x])if len(x)>1 else None
            means.append(dict(m=m,key=name,records=n0,units=len(g),repeats=len(x),
                         seed_sd=seeds.std(ddof=1)if seeds is not None else '',
                         active_ids=np.isfinite(u['active']).sum(),energy_ids=np.isfinite(u['energy']).sum(),
                         **{s:np.nanmean(t)for s,t in u.items()}))
            for i,group in enumerate(g):
                group_rows.append(dict(m=m,key=name,group=group,records=n[i],**{s:t[i]for s,t in u.items()}))
            if 'origin'in d:
                labels=[]
                for group in g:
                    name0=np.unique(d['origin'][d['ids']==group])
                    assert len(name0)==1
                    labels.append(name0[0])
                for z in set(labels):
                    sel=np.array(labels)==z
                    strata.append(dict(m=m,key=name,origin=z,records=n[sel].sum(),groups=sel.sum(),
                      **{s:np.nanmean(t[sel])if np.isfinite(t[sel]).any()else''for s,t in u.items()}))
        if prefix not in LATE:continue
        for main,controls in PAIRED.items():
            a=stats[main]
            differences=np.stack([stats[k]['mean']-a['mean']for k in controls],axis=1)
            seed=2313000000+100*LATE.index(prefix)+m
            p=flip(differences,seed)
            boot=axes(len(g),1)[0]@differences
            bounds=np.quantile(boot,[.025,.975],axis=0)
            for j,k in enumerate(controls):
                b=stats[k];delta=differences[:,j]
                hi0,hi1=confidence(delta)
                comparisons[main].append(dict(m=m,key=main,other=k,mean=a['mean'].mean(),alt=b['mean'].mean(),
                   delta=delta.mean(),percent=100.*delta.mean()/b['mean'].mean(),wins=(delta>0.).sum(),groups=len(g),
                   low=hi0,high=hi1,boot_low=bounds[0,j],boot_high=bounds[1,j],p=p[j],holm='',
                   active=np.nanmean(b['active']-a['active']),energy=np.nanmean(b['energy']-a['energy']),
                   complete=np.nanmean(b['complete']-a['complete']),seed=seed if len(g)>24 else ''))
    for key,rows in [('means',means),('groups',group_rows),('origin',strata),('weights',weights)]:
        if rows:write(f'audio_{prefix}_{key}',rows)
    for main,rows in comparisons.items():
        if not rows:continue
        holm(rows)
        write(f'audio_{prefix}_{main}_comparisons',rows)
        print(prefix,main,len(rows),'wins',sum(r['delta']>0 and r['holm']<.05 for r in rows),
              'losses',sum(r['delta']<0 and r['holm']<.05 for r in rows),flush=True)
def articulation():
    d=material('vibrato',2);rows=[];summary=[]
    for k,x in d.items():
        if not k.startswith('risk_'):continue
        values=x.mean((0,2),dtype=float)
        score=[];n=0
        for group in np.unique(d['ids']):
            inside=d['ids']==group
            by_pitch=[]
            for pitch in np.unique(d['pitch'][inside]):
                j=inside&(d['pitch']==pitch)
                yes=j&d['vibrato'];no=j&~d['vibrato']
                if not yes.any()or not no.any():continue
                a,b=values[no].mean(),values[yes].mean()
                rows.append(dict(key=k[5:],group=group,pitch=pitch,n_no=no.sum(),n_yes=yes.sum(),no=a,yes=b))
                by_pitch.append([a,b]);n+=1
            assert len(by_pitch)>0
            score.append(np.mean(by_pitch,axis=0))
        q=np.array(score)
        assert q.shape==(5,2)and n==81
        summary.append(dict(key=k[5:],pairs=n,groups=len(q),no=q[:,0].mean(),yes=q[:,1].mean(),
                       delta=(q[:,1]-q[:,0]).mean()))
    write('audio_vibrato_pairs',rows);write('audio_vibrato_conditions',summary)
if __name__=='__main__':
    names=sys.argv[1:]or (*LATE,*OLD)
    for name in names:report(name)
    if 'vibrato'in names:articulation()
