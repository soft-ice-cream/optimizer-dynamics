"""Read-only reproducibility check for compact score archives. NumPy only.

Run this in resoss_adaptive. No signal, PyTorch or model weight is needed.
Reassess every pair by enumerating subset sums of absolute differences.
"""
from rotorx_core import *
NETWORK=('shared_proj','jointgru','selection','wide_cv_clip','canon','harmonic','edges',
          'split','reverse','frozen','spectral0','stack')
WITHIN=('canon','harmonic','edges','split','reverse','frozen','stack')
LABELS={'':('projection','hard rawclock flat linear refclock constant'),
        'real_':('realGLS','hard projection'),
        'balance_':('pooled4','hard projection pooled moment4 constant4 moment1 last1 linear')}
def ensure(flag,*info):
    if not flag:raise AssertionError(info)
def subsets(x):
    a=np.array([0.])
    for e in x:a=np.r_[a,a+e]
    return np.sort(a)
def exact(shift):
    # The two tails are mirror images; use an inclusive lower-tail count.
    values=np.abs(shift)
    if np.max(values)==0.:return 1.
    eps=np.max(values)*1.e-11
    if abs(shift.sum())<=eps:return 1.
    limit=.5*(values.sum()-abs(shift.sum())+eps)
    p=len(values)//2
    a=subsets(values[:p]);b=subsets(values[p:])
    return np.searchsorted(a,limit-b,side='right').sum()/2**(len(shift)-1)
def gather(path,m,slot,expected,grid,kind):
    d=load(path)
    ids=d['ids']
    names,ix,count=np.unique(ids,return_inverse=True,return_counts=True)
    ix=ix.ravel()
    rec=d['notes'if kind else'records']
    n=14 if slot=='sol'else(12 if slot=='short'else 24)
    ensure(len(names)==n and (n==14 or np.array_equal(count,np.full(n,50))),path)
    ensure(len(rec)==len(ids)==len(np.unique(rec)) and np.array_equal(d['grid'],grid),path)
    ensure(int(d['m'if kind else'order'])==m,path)
    if kind:ensure(set(d['methods'])==set(expected) and tuple(d['sizes'])==(5,40),path)
    z={}
    for name,risk in d.items():
        if kind:
            if not name[0].isdigit():continue
            size,method=name.split('_',1)
        else:
            if not name.startswith('risk_'):continue
            size,method='0',name[5:]
        ensure(risk.shape[1:]==(len(rec),len(grid)) and risk.ndim==3 and risk.shape[0]in ((3,)if kind else(1,3,5)),path,name)
        ensure(np.isfinite(risk).all()and np.min(risk)>=0,path,name)
        per=risk.astype(float).mean(axis=(0,2))
        z[(str(m),size,method)]=np.bincount(ix,weights=per)/count
    return names,z
def check(tag,main,control,paths,groups,grid,kind=False):
    stored=read(tag+'_means');pairs=read(tag+'_comparisons')
    z={};names={}
    for m,path in paths.items():
        names[str(m)],v=gather(path,m,groups,[main,*control],grid,kind)
        z.update(v)
    index=lambda r:(r['m'],r.get('n','0'),r['teacher']if kind else r['key'])
    ensure(len(stored)==len(z)and set(map(index,stored))==set(z),tag)
    record=read(tag+'_groups')
    ensure(len(record)==sum(map(len,z.values())),tag)
    ensure(len(record)==len(set((index(r),r['group'])for r in record)),tag)
    differences=[abs(z[index(r)].mean()-float(r['mean']))for r in stored]
    for row in record:
        key=index(row)
        j=np.flatnonzero(names[row['m']].astype(str)==row['group'])
        ensure(len(j)==1,tag,key,row)
        differences.append(abs(z[key][j[0]]-float(row['mean'])))
    expected={(m,n,k)for m in names for n in (('5','40')if kind else ('0',))for k in control}
    keys=[(r['m'],r.get('n','0'),r['other'])for r in pairs]
    ensure(len(keys)==len(expected) and set(keys)==expected,tag)
    recomputed=[]
    for (m,n,k),row in zip(keys,pairs):
        chosen=main[k]if isinstance(main,dict)else main
        ensure(kind or row['key']==chosen,tag,k)
        alt=z[(m,n,k)];a=z[(m,n,chosen)];delta=alt-a
        diffs=dict(alt=alt.mean(),mean=a.mean(),delta=delta.mean(),p=exact(delta),wins=np.sum(delta>0))
        recomputed.append(diffs['p'])
        differences.extend(abs(float(row[k])-v)for k,v in diffs.items())
    ps=np.array(recomputed)
    order=np.argsort(ps)
    holm=np.minimum(1.,np.maximum.accumulate(ps[order]*np.arange(len(order),0,-1)))
    differences.extend(abs(holm-np.array([float(pairs[j]['holm'])for j in order])))
    err=max(differences)
    ensure(err<1.e-11,tag,err)
    return len(z),len(pairs),err
def audit(tangent=False,rate=False,prior=False,path=False,partial=False):
    rows=[]
    for tag in ('rotor','music','local','tail','tail_local','short','short_local'):
        slot={'music':'sol','local':'rotor'}.get(tag,tag.replace('_local',''))
        split='local'if tag.endswith('local')else'source'
        grid=HORIZONS[:3]if slot=='tail'else HORIZONS
        paths={m:SAVE/f'{slot}{m}_{split}.npz'for m in (2,3,4)}
        rows.append(check(tag,'half',WITHIN if split=='local'else NETWORK,paths,slot,grid))
    for head,(main,controls)in LABELS.items():
        for tag,grid in zip(('old','tail','far'),(HORIZONS,HORIZONS[:3],(8,8))):
            paths={m:SAVE/f'teach_{head}{tag}_{m}.npz'for m in (2,3,4)}
            rows.append(check('teacher_'+head+tag,main,controls.split(),paths,'rotor',grid,True))
    if tangent:
        controls=('base','plain','split','reverse','jitter','bend','drift','unscaled','raw_shared','local_half','source_half')
        for tag,grid in zip(('rotor','tail','short','far'),(HORIZONS,HORIZONS[:3],HORIZONS,(8,8))):
            paths={m:SAVE/f'tangent_{tag}_{m}.npz'for m in (2,3,4)}
            rows.append(check('tangent_'+tag,'shared',controls,paths,tag,grid))
    families=(['rate']if rate else[])+(['prior']if prior else[])+(['path']if path else[])+(['partial']if partial else[])
    for prefix in families:
        main='rate'
        controls=('base','constant','square','cube','split','reverse','first','target',
                  'white','white_inv','white_rate','speed_split','acceleration','scale',
                  'confidence','temperature','precision')
        if prefix=='prior':controls+=('uniform','uniform_rate','uniform_white_rate','broad','bridge')
        if prefix=='path':
            main='brown'
            controls=('base','white','split','linear','white_linear','constant','bridge',
                      'uniform','uniform_rate','uniform_white_rate','local_half','source_half')
        if prefix=='partial':
            main={f'{k}_{s}_without':f'{k}_{s}_with'for k in ('brown','jitter')for s in ('marginal','cross','adjust')}
            controls=tuple(main)
        for tag in ('wide','even','d05','d10','d15','d20','d25','d30','rotor','tail','far'):
            if prefix=='path' and path=='wide' and tag not in ('d10','d30','wide'):continue
            grid={'tail':HORIZONS[:3],'far':(8,8)}.get(tag,HORIZONS)
            slot='short'if tag in ('even','d05','d15','d25')else'rotor'
            paths={m:SAVE/f'{prefix}_{tag}_{m}.npz'for m in (2,3,4)}
            rows.append(check(prefix+'_'+tag,main,controls,paths,slot,grid))
        for name,parts0 in [('wide',('d10','d30')),('even',('d05','d15','d25'))]:
            if prefix=='path' and path=='wide' and name=='even':continue
            for m in (2,3,4):
                d=load(SAVE/f'{prefix}_{name}_{m}.npz')
                parts1=[load(SAVE/f'{prefix}_{k}_{m}.npz')for k in parts0]
                for k,a in d.items():
                    if k.startswith('risk_'):ensure(np.array_equal(a,np.mean([p[k]for p in parts1],axis=0,dtype=float)),name,k)
                    elif k in ('ids','records','grid'):ensure(all(np.array_equal(a,p[k])for p in parts1),name,k)
    ntest,comparisons=np.sum(np.array(rows)[:,:2].astype(int),axis=0)
    print(f'PASS {len(rows)} families | {ntest} method means | {comparisons} comparisons | maximum error {max(r[2] for r in rows):.3g}')
if __name__=='__main__':audit('tangent'in sys.argv,'rate'in sys.argv,'prior'in sys.argv,
                              'wide'if 'wide'in sys.argv else 'path'in sys.argv,'partial'in sys.argv)
