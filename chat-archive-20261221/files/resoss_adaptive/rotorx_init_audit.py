"""Reproduce the earlier paired and full-lag experiments with separate streams.

Run after the original *_scores.csv are available. No latent or test
measurements are added. A full batch always covers the same repetitions in
every configuration, in the original order and with both signs balanced.
"""
from rotorx_core import *
import rotorx_pair_study as paired
import rotorx_graph_study as graph
from rotorx_report import holm
from scipy.stats import binomtest
from collections import defaultdict

OFFSET=4000000
BATCH=8
LOOPS=('pair','graph')
def nrows(tag,limit):
    if not BATCH<=limit<=48 or limit%BATCH:raise ValueError('replay count')
    return 48 if tag=='pair'else limit
def source(tag):
    rows=read(tag+'_scores')
    data={int(r['seed']):r for r in rows}
    if len(rows)!=len(data):raise ArithmeticError('repeated seed')
    return data
def groups(tag,limit):
    count=nrows(tag,limit)
    module=paired if tag=='pair'else graph
    for start in range(0,count,BATCH):
        for n in module.SIZES:
            for j in range(len(module.CASES)):
                for m in ((0,)if tag=='pair'else (2,3,4)):
                    yield n,m,j,start
def seedof(tag,n,m,j,i):
    if tag=='pair':return paired.source(n,j,i)
    return 2316500000+100000*(m-2)+10000*graph.SIZES.index(n)+100*j+i
def path(tag,n,m,j,start):return SAVE/f'init_check_{tag}_{n}_{m}_{j}_{start}.npz'
def replay(tag,n,m,j,i):
    seed=seedof(tag,n,m,j,i)
    sign=2*(i%2)-1
    if tag=='pair':
        law,scale=paired.CASES[j]
        u,s=paired.generate(n,seed,law,scale,sign)
        z,_=paired.evaluate(u,s,networks=paired.NETS,seed=seed+OFFSET)
        truth=paired.truth(paired.NODES,scale,sign)
        weight=paired.MASS
    else:
        law,q,noise,kind=graph.CASES[j]
        u,v=graph.observe_new(n,m,q,noise,law,kind,sign,seed)
        z=graph.fit(u,v,kind,graph.NETS,seed+OFFSET)
        truth=graph.truth(graph.NODES,q,m,sign,law,kind)
        weight=graph.MASS
    return {k:weight@((value-truth)**2)for k,value in z.items()}
def run(worker=0,total=1,limit=32,seconds=0):
    if not 0<=worker<total:raise ValueError('worker')
    begin=time.perf_counter()
    for tag in LOOPS:
        original=source(tag)
        header=list(next(iter(original.values())))
        labels=header[header.index('sign')+1:]
        nets=[k for k in labels if k.startswith('net_')]
        direct=[k for k in labels if k not in nets]
        for serial,(n,m,j,start)in enumerate(groups(tag,limit)):
            # Balance blocks within every configuration across two workers.
            if (serial+start//BATCH)%total!=worker:continue
            dest=path(tag,n,m,j,start)
            if dest.exists():continue
            if seconds>0 and time.perf_counter()-begin>=seconds:
                print('time budget before batch',tag,n,m,j,start,flush=True)
                return
            t0=time.perf_counter()
            seeds=[];risks=[];errors=[]
            for i in range(start,start+BATCH):
                seed=seedof(tag,n,m,j,i)
                old=original[seed]
                z=replay(tag,n,m,j,i)
                if set(z)!=set(labels):raise ArithmeticError(('outputs',set(z)^set(labels)))
                err=max(abs(z[k]-float(old[k]))for k in direct)
                if not np.isfinite(list(z.values())).all()or err>1.e-9:
                    raise ArithmeticError(('direct replay',seed,err))
                errors.append(err);risks.append([z[k]for k in nets]);seeds.append(seed)
            elapsed=time.perf_counter()-t0
            archive(dest,dict(n=n,m=m,case=j,start=start,names=nets,offset=OFFSET,checked=len(direct),
                              seconds=elapsed,errors=errors,scores=risks,seeds=seeds),True)
            print(tag,n,m,j,start,round(elapsed,2),flush=True)
def correction(tag,replayed,original):
    tests=paired.ASSIGN if tag=='pair'else graph.FOCUS
    result=[]
    for mode in ('same','separate'):
        trials=defaultdict(lambda:defaultdict(list))
        for row in replayed:
            ref=original[row['seed']]
            z=ref if mode=='same'else {**ref,**row}
            group=(ref['n'],ref.get('m',''),ref['case'])
            for k in list(ref)[list(ref).index('sign')+1:]:trials[group][k].append(float(z[k]))
        for primary,others in tests.items():
            checks=[]
            for group,values in trials.items():
                x=np.array(values[primary])
                for other in others:
                    y=np.array(values[other]);d=y-x
                    w=int((d>0.).sum());l=int((d<0.).sum())
                    p=binomtest(w,w+l).pvalue if w+l else 1.
                    checks.append(dict(other=other,p=p,w=w,l=l,delta=d.mean(),pct=100.*d.mean()/y.mean()))
            holm(checks)
            for r in checks:
                s=r['w']-r['l']
                r['state']='uncertain'if r['holm']>=.05 else('discordant'if s*r['delta']<=0. else'win'if s>0 else'loss')
            for other in others:
                v=[r for r in checks if r['other']==other]
                result.append(dict(mode=mode,key=primary,other=other,cases=len(v),runs=len(x),
                    **{k:sum(r['state']==k for r in v)for k in ('win','loss','uncertain','discordant')},
                    median_pct=np.median([r['pct']for r in v])))
    return result
def report(limit=32):
    for tag in LOOPS:
        original=source(tag)
        records=[];seconds=0.
        expected={x for x in next(iter(original.values()))if x.startswith('net_')}
        for n,m,j,start in groups(tag,limit):
            z=load(path(tag,n,m,j,start))
            nets=tuple(map(str,z['names']))
            if set(nets)!=expected or int(z['offset'])!=OFFSET:raise ArithmeticError('archive format')
            seconds+=float(z['seconds'])
            for a,seed in enumerate(z['seeds']):
                seed=int(seed);old=original[seed]
                if seed!=seedof(tag,n,m,j,start+a):raise ArithmeticError('archive order')
                meta={k:old[k]for k in list(old)[:list(old).index('sign')+1]}
                meta['seed']=seed
                records.append(dict(**meta,init_seed=seed+OFFSET,checked=int(z['checked']),error=z['errors'][a],
                                    **dict(zip(nets,z['scores'][a]))))
        records.sort(key=lambda v:v['seed'])
        counts=correction(tag,records,original)
        write(tag+'_init_scores',records)
        write(tag+'_init_combined',counts)
        print(tag,'runs',len(records),'direct',records[0]['checked'],'max error',max(z['error']for z in records),
              'seconds',round(seconds,2),flush=True)
        for label in ('same','separate'):
            for key in dict.fromkeys(r['key']for r in counts):
                q=[r for r in counts if r['mode']==label and r['key']==key]
                print(label,key,*[sum(v[k]for v in q)for k in ('win','loss','uncertain','discordant')])
if __name__=='__main__':
    if len(sys.argv)==1:run();report()
    elif sys.argv[1]=='run':run(*map(int,sys.argv[2:]))
    elif sys.argv[1]=='report':report(*map(int,sys.argv[2:]))
    else:raise ValueError('run or report')
