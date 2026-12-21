"""Rebuild reported contrasts using only CSVs, this file and NumPy.

Run from any directory with:
    python -B rotorx_light_audit.py
No model, recording, per-record archive, network or write access is required.
This verifies operations AFTER averaging within each natural group.
"""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import csv,sys
import numpy as np
from collections import defaultdict
ROOT=Path(__file__).resolve().parent/'results'
TAGS=('wide','even','d05','d10','d15','d20','d25','d30','rotor','tail','far')
CHECKS=[]
def read(stem):
    file=ROOT/f'rotorx_{stem}.csv'
    with file.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def require(ok,*args):
    if not ok:raise ArithmeticError(args)
def subsets(x):
    arr=np.array([0.])
    for k in x:arr=np.concatenate([arr,arr+k])
    return np.sort(arr)
def p_exact(x):
    # Count one tail using sorted absolute subset sums, double by symmetry.
    require(len(x)<=24 and np.isfinite(x).all(),'group count')
    scale=np.max(abs(x))
    if scale==0:return 1.
    magnitude=abs(x)/scale
    obs=abs(np.sum(x/scale))-1.e-11
    if obs<=0:return 1.
    k=len(x)//2
    a=subsets(magnitude[:k]);b=subsets(magnitude[k:])
    limit=.5*(magnitude.sum()-obs)
    return np.searchsorted(b,limit-a,side='right').sum()/2**(len(x)-1)
def monte(matrix,seed):
    rng=np.random.default_rng(seed)
    x=np.asarray(matrix,dtype=float)
    require(x.ndim==2 and x.shape[1]>24 and np.isfinite(x).all(),'randomization')
    threshold=abs(x.sum(1))-1.e-11*np.max(abs(x),axis=1)
    counts=np.ones(len(x),int)
    for _ in range(128):
        signs=(2*rng.integers(2,size=(4096,x.shape[1]),dtype=np.int8)-1).astype(float)
        counts+=np.count_nonzero(abs(x@signs.T)>=threshold[:,None],axis=1)
    return counts/524289.
def holm(p,rows):
    p=np.asarray(p)
    order=np.argsort(p)
    adj=np.minimum(1.,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return max(abs(p-np.array([float(r['p'])for r in rows])).max(),
               abs(adj-np.array([float(rows[j]['holm'])for j in order])).max())
def difference(row,**expected):
    values=[]
    for key,v in expected.items():
        y=float(row[key])
        require(np.isfinite(y)and np.isfinite(v),'nonfinite',key)
        values.append(abs(y-v))
    return max(values)
def summary(tag,means,groups,pairs,err):
    require(np.isfinite(err)and err<2.e-10,tag,err)
    CHECKS.append((tag,means,groups,pairs,err))
def ordinary(tag,families,teacher=None):
    def key(r):return r['m'],r.get('n',''),r['teacher'if teacher else'key']
    means=read(tag+'_means');g=read(tag+'_groups')
    by=defaultdict(dict);err=0.
    metrics=['mean']
    if tag.startswith(('drop_','fusion_')):metrics+=['nmse','normalized']
    if tag.startswith('audio_'):metrics+=['energy','active','complete']
    for row in g:
        d=by[key(row)]
        require(row['group']not in d,'duplicate',tag,key(row))
        d[row['group']]=[float(row[t])for t in metrics]
    require(len(means)==len(by)and set(map(key,means))==set(by),tag,'accounting')
    values={k:np.array(list(d.values()),float)for k,d in by.items()}
    for row in means:
        a=values[key(row)]
        require(len(a) in ((42,48,49)if tag=='audio_musiclate'else
                (14,)if tag in ('audio_solate','music')else(12,)if any(s in tag for s in ('short','even','d05','d15','d25'))else(24,)),tag,key(row),len(a))
        require(np.isfinite(a[:,0]).all(),tag,key(row))
        err=max(err,difference(row,**dict(zip(metrics,np.nanmean(a,axis=0)))))
    count=0
    for suffix,size in families.items():
        rows=read(tag+'_'+suffix)
        require(len(rows)==size,tag,suffix,size,len(rows))
        seen=set();matrix=[];random=defaultdict(list)
        for i,r in enumerate(rows):
            left=r['m'],r.get('n',''),teacher or r['key']
            right=(*left[:2],r['other'])
            require((left,right)not in seen,tag,'duplicate pair')
            seen.add((left,right))
            require(list(by[left])==list(by[right]),tag,'pair labels')
            a,b=values[left],values[right]
            v=b-a;delta=v[:,0]
            matrix.append(delta)
            if len(delta)>24:random[int(r['seed'])].append(i)
            expected=dict(mean=a[:,0].mean(),alt=b[:,0].mean(),delta=delta.mean(),
                        wins=np.count_nonzero(delta>0.))
            for name,val in zip(metrics[1:],np.nanmean(v,axis=0)[1:]):expected[name]=val
            expected['groups'if'groups'in r else'units']=len(a)
            err=max(err,difference(r,**expected))
        p=np.array([p_exact(x)if len(x)<=24 else 0. for x in matrix])
        for seed,index in random.items():p[index]=monte([matrix[i]for i in index],seed)
        err=max(err,holm(p,rows))
        count+=len(rows)
    summary(tag,len(means),len(g),count,err)
def legacy():
    for tag in ('rotor','music','local','tail','tail_local','short','short_local'):
        ordinary(tag,{'comparisons':21 if tag.endswith('local')else 36})
    for label,teacher,size in [('', 'projection',36),('real_','realGLS',12),('balance_','pooled4',48)]:
        for name in ('old','tail','far'):
            ordinary('teacher_'+label+name,{'comparisons':size},teacher)
    for tag in ('rotor','tail','short','far'):ordinary('tangent_'+tag,{'comparisons':33})
    for method,count in [('rate',51),('prior',66),('partial',18),('path',36)]:
        for tag in TAGS:ordinary(method+'_'+tag,{'comparisons':count})
    for tag in ('musiclate','solate'):
        ordinary('audio_'+tag,{'P_joint_comparisons':87,'A_dynamic_comparisons':30})
def sensors():
    for tag in TAGS[:-1]:
        ordinary('multi_'+tag,{'comparisons':87,'neural':27})
        ordinary('drop_'+tag,{'clock1_comparisons':93,'band1_comparisons':51,'gate_clock_comparisons':39})
def fusion():
    for tag in TAGS[:-1]:
        ordinary('fusion_'+tag,{'ridge_clock_comparisons':81,'finite_clock_comparisons':66,
                  'ridge_dot_clock_comparisons':48,'gate_clock_comparisons':84})
def mechanisms():
    for tag,count in [('pair_real_rotor',20),('pair_real_d10',20),('pair_real_d30',20),
                  ('resonant_real',36),('local_real',72),('resistance_real',36)]:
        def key(r):return r.get('tag',tag),r['m'],r['key']
        metrics=('mean','adjacent')if tag.startswith('pair_real')else('mean',)
        groups=read(tag+'_groups')
        table=defaultdict(dict);err=0.
        for r in groups:
            d=table[key(r)]
            require(r['group']not in d,tag,'duplicate group')
            d[r['group']]=[float(r[t])for t in metrics]
        means=read(tag+'_means')
        require(len(means)==len(table)and set(map(key,means))==set(table),tag,'means')
        tests=read(tag+'_tests')
        require(len(tests)==len(set(map(key,tests)))==count,tag,'test count')
        stats={};p=[]
        for r in means:
            a=np.array(list(table[key(r)].values()))
            require(len(a)==24 and np.isfinite(a).all(),tag)
            q=a[:,0]
            d=dict(groups=len(q),wins=np.count_nonzero(q>0.),median=np.median(q),
                       **dict(zip(metrics,a.mean(0))))
            stats[key(r)]=d
            err=max(err,difference(r,**d))
        for r in tests:
            err=max(err,difference(r,**stats[key(r)]))
            x=np.array(list(table[key(r)].values()))[:,0]
            p.append(p_exact(x))
        summary(tag,len(means),len(groups),count,max(err,holm(p,tests)))
def cumulant():
    for tag in ('rotor','d10','d30'):
        prefix='cumulant_'+tag
        groups=read(prefix+'_groups')
        by=defaultdict(dict)
        err=0.
        for r in groups:by[r['key'],r['m']][r['group']]=float(r['mean'])
        n=0
        for name,size in [('main',12),('cross',10),('extra',8)]:
            rows=read(prefix+'_'+name);p=[]
            require(len(rows)==size,tag,name)
            for r in rows:
                x=np.array(list(by[r['key'],r['m']].values()))
                require(len(x)==24,tag,name)
                p.append(p_exact(x))
                err=max(err,difference(r,mean=x.mean(),wins=np.count_nonzero(x>0.)))
            err=max(err,holm(p,rows));n+=len(rows)
        summary(prefix,n,n*24,n,err)
def diagnostic():
    groups=read('drop_identity_groups')
    by=defaultdict(dict)
    fields=('delta','distance','harm','gain','hurt','help')
    for r in groups:
        index=(r['tag'],r['m'],r['key'],r['metric'])
        by[index][r['group']]=[float(r[k])for k in fields]
    for tag in TAGS[:-1]:
        rows=read('drop_'+tag+'_identity')
        require(len(rows)==30,tag)
        p=[];err=0.;n=0
        for r in rows:
            x=np.array(list(by[tag,r['m'],r['key'],r['metric']].values()))
            require(len(x)==int(r['groups']),tag,'diagnostic counts')
            d=x[:,0]-x[:,1];p.append(p_exact(d));n+=len(d)
            err=max(err,difference(r,**dict(zip(fields,x.mean(0))),residual=d.mean(),wins=np.count_nonzero(d>0.)))
        summary('identity_'+tag,len(rows),n,len(rows),max(err,holm(p,rows)))
def training_runs(tag,number,tests,initial=2315000000,sizes=(512,4096)):
    from math import comb
    cases=read(tag+'_scores')
    fields=('n','case','law','scale')if tag=='pair'else('n','m','case','law','q','noise','kind')
    fields_all=list(cases[0])
    require(tuple(fields_all[:len(fields)+2])==(*fields,'seed','sign'),'schema')
    names=fields_all[len(fields)+2:]
    def key(r):return tuple(r[k]for k in fields)
    scores=defaultdict(list);seen=set();err=0.
    for r in cases:
        n,j=int(r['n']),int(r['case'])
        i=len(scores[key(r)])
        seed=(initial+10000*j+1000*sizes.index(n)+i if tag=='pair'else
              initial+100000*(int(r['m'])-2)+10000*sizes.index(n)+100*j+i)
        require(seed==int(r['seed'])and seed not in seen and int(r['sign'])==2*(i%2)-1,'paired trial',seed)
        seen.add(seed)
        scores[key(r)].append([float(r[k])for k in names])
    require(len(scores)==number and all(len(a)==48 for a in scores.values()),'paired counts')
    a={(k,name):v for k,values in scores.items()for name,v in zip(names,np.array(values).T)}
    means=read(tag+'_means')
    require(len(a)==len(means)and set(a)=={(key(r),r['key'])for r in means},'paired means')
    for r in means:
        z=a[key(r),r['key']]
        require(np.all((z>=0.)&np.isfinite(z))and(tag!='pair'or np.max(z)<=1.),'paired risk')
        err=max(err,difference(r,risk=z.mean(),runs=len(z),risk_sd=z.std(ddof=1),
                       median=np.median(z),high=np.quantile(z,.95),risk_plus=z[1::2].mean(),
                       risk_minus=z[::2].mean()))
    count=0
    for model,size in tests:
        rows=read(tag+'_'+model+'_contrasts')
        require(len(rows)==size==len({(key(r),r['other'])for r in rows}),'paired contrast count')
        p=[]
        for r in rows:
            require(r['key']==model,'model')
            x=a[key(r),model];y=a[key(r),r['other']]
            d=y-x;u=int((d>0.).sum());v=int((d<0.).sum());n=u+v
            p.append(min(1.,2.*sum(comb(n,i)for i in range(min(u,v)+1))/2**n))
            radius=d.std(ddof=1)*2.0117405137297655/np.sqrt(48.)
            expected='uncertain'if float(r['holm'])>=.05 else('discordant'if (u-v)*d.mean()<=0. else'win'if u>v else'loss')
            require(r['direction']==expected,'direction')
            err=max(err,difference(r,runs=48,mean=x.mean(),alt=y.mean(),delta=d.mean(),wins=u,losses=v,
               lo=d.mean()-radius,hi=d.mean()+radius,percent=100.*d.mean()/y.mean()))
        count+=len(p);err=max(err,holm(p,rows))
    summary(tag+'_training',len(means),len(cases)*len(names),count,err)
def paired():
    training_runs('pair',24,[('sphere_cv',432),('net_sphere_cv',168)])
def graph():
    training_runs('graph',54,[('aggregate_loose',1458),('net_aggregate_loose',486)],2316500000,(1024,4096))
def exposure():
    labels=('frame_drift_cal','net_frame_drift_cal','point_drift_cal','net_point_drift_cal',
            'velocity_coherent_cal','net_velocity_coherent_cal')
    counts=(40,39,40,39,36,35)
    training_runs('exposure',84,[(k,84*n)for k,n in zip(labels,counts)],2317000000,(1024,4096))
    rows=[]
    for k in labels:rows.extend(read('exposure_'+k+'_contrasts'))
    common(rows,counts,'exposure',0)
    initialization(rows,counts)
def common(rows,counts,tag,n):
    p=np.array([float(r['p'])for r in rows])
    ix=np.argsort(p)
    q=np.zeros_like(p);q[ix]=np.minimum(1.,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))))
    tables=defaultdict(list)
    for r,a in zip(rows,q):
        if a>=.05:state='uncertain'
        elif (int(r['wins'])-int(r['losses']))*float(r['delta'])<=0.:state='discordant'
        else:state='win'if int(r['wins'])>int(r['losses'])else 'loss'
        tables[r['key'],r['other']].append((state,float(r['percent'])))
    audit=read(tag+'_combined')
    require(len(audit)==len(tables)==sum(counts),'common test correction')
    err=0.
    for r in audit:
        data=tables.pop((r['key'],r['other']))
        names,values=zip(*data)
        require(len(names)==84,'common count')
        err=max(err,difference(r,cases=84,median_pct=np.median(values),
             **{k:names.count(k)for k in ('win','loss','uncertain','discordant')}))
    summary(tag+'_common',0,n,len(rows)if n else 0,err)
def initialization(reference,counts):
    from math import comb
    full=read('exposure_scores')
    rerun=read('exposure_init_scores')
    fields=list(full[0])[:9]
    direct={x for x in list(full[0])[9:]if not x.startswith('net_')}
    nets={r[k]for r in reference for k in ('key','other')if r[k].startswith('net_')}
    require(len(full)==len(rerun)==4032 and set(list(rerun[0])[12:])==nets,'initialization coverage')
    scores=defaultdict(lambda:defaultdict(list))
    names=sorted(nets|direct)
    for old,new in zip(full,rerun):
        require(all(old[x]==new[x]for x in fields),'repeat metadata')
        require(int(new['init_seed'])==int(old['seed'])+1000000,'independent stream')
        require(int(new['checked'])==len(direct)and 0<=float(new['error'])<1.e-9,'unchanged scores')
        key=tuple(new[x]for x in fields[:3])
        for name in names:scores[key][name].append(float((new if name in nets else old)[name]))
    tests=[]
    for r in reference:
        key=tuple(r[x]for x in fields[:3])
        x=np.array(scores[key][r['key']]);y=np.array(scores[key][r['other']])
        require(len(x)==len(y)==48 and np.isfinite(x+y).all()and np.min(np.r_[x,y])>=0.,'init risk')
        d=y-x;win=int(np.sum(d>0.));loss=int(np.sum(d<0.))
        n=win+loss
        p=min(1.,2.*sum(comb(n,j)for j in range(min(win,loss)+1))/2**n)
        tests.append(dict(key=r['key'],other=r['other'],wins=win,losses=loss,p=p,
                           delta=np.mean(d),percent=100.*np.mean(d)/np.mean(y)))
    common(tests,counts,'exposure_init',len(nets)*len(rerun))
def earlier():
    from math import comb
    for tag,fields,groups,counts in (('pair',6,24,(18,7)),('graph',9,54,(27,9))):
        original=read(tag+'_scores')
        rerun=read(tag+'_init_scores')
        checks=read(tag+'_init_combined')
        n=len(rerun)//groups
        require(n in range(8,49,8)and len(rerun)==groups*n and (tag!='pair'or n==48),'rerun count')
        by_seed={int(r['seed']):r for j,r in enumerate(original)if j%48<n}
        meta=list(original[0])[:fields]
        names=list(original[0])[fields:]
        nets={k for k in names if k.startswith('net_')}
        require(set(list(rerun[0])[fields+3:])==nets,'network fields')
        scores=defaultdict(list)
        for r in rerun:
            seed=int(r['seed'])
            old=by_seed.pop(seed)
            require(all(old[k]==r[k]for k in meta)and int(r['init_seed'])==seed+4000000,'seed replay')
            require(int(r['checked'])==len(names)-len(nets)and 0<=float(r['error'])<1.e-9,'base risks')
            group=tuple(old[k]for k in meta[:-2])
            scores[group].append([[float(old[k]),float(r.get(k,old[k]))]for k in names])
        require(not by_seed and len(scores)==groups and len(checks)==2*sum(counts),'seed coverage')
        arrays=np.array(list(scores.values()))
        require(arrays.shape==(groups,n,len(names),2)and np.isfinite(arrays).all()and arrays.min()>=0.,'risk tensor')
        err=0.
        for mode,v in zip(('same','separate'),np.moveaxis(arrays,3,0)):
            labels=list(dict.fromkeys(r['key']for r in checks))
            require(len(labels)==2,'families')
            for key,count in zip(labels,counts):
                entries=[r for r in checks if r['mode']==mode and r['key']==key]
                controls={r['other']for r in read(tag+'_'+key+'_contrasts')}
                require(len(entries)==count and {r['other']for r in entries}==controls,'controls')
                a=v[:,:,names.index(key)]
                b=v[:,:,[names.index(r['other'])for r in entries]]
                d=b-a[:,:,None]
                w=(d>0.).sum(1);l=(d<0.).sum(1)
                p=np.array([min(1.,2.*sum(comb(int(t),i)for i in range(int(k)+1))/2**int(t))
                             for k,t in zip(np.minimum(w,l).ravel(),(w+l).ravel())])
                ix=np.argsort(p)
                q=np.zeros_like(p)
                q[ix]=np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p))))
                q=q.reshape(w.shape)
                delta=d.mean(1)
                sign=np.sign(w-l)
                states=np.where(q>=.05,'uncertain',np.where(sign*delta<=0.,'discordant',
                                         np.where(sign>0.,'win','loss')))
                pct=np.median(100.*delta/b.mean(1),axis=0)
                for j,r in enumerate(entries):
                    err=max(err,difference(r,cases=groups,runs=n,median_pct=pct[j],
                         **{k:np.sum(states[:,j]==k)for k in ('win','loss','uncertain','discordant')}))
        summary(tag+'_init',0,len(nets)*len(rerun),len(checks)*groups,err)
def run():
    for fn in (legacy,sensors,cumulant,diagnostic,paired,mechanisms,fusion,graph,exposure,earlier):
        if len(sys.argv)>1 and fn.__name__ not in sys.argv[1:]:continue
        i=len(CHECKS)
        fn()
        v=np.array([r[1:]for r in CHECKS[i:]])
        print(fn.__name__,'method means',int(v[:,0].sum()),'comparisons',int(v[:,2].sum()),
              'max error',f'{v[:,3].max():.3g}',flush=True)
    require(CHECKS,'unknown family')
    print('PASS',len(CHECKS),'tables,',sum(int(r[2])for r in CHECKS),'group values,',
          sum(int(r[3])for r in CHECKS),'contrasts')
if __name__=='__main__':run()
