"""New independent trials of multi-lag weak-exposure calibration."""
from rotorx_exposure_controls import *
from scipy.stats import binomtest
from rotorx_report import holm,confidence

CASES=PILOT
SIZES=(1024,4096)
REPEATS=48
BASE=2317000000
INIT_OFFSET=1000000
RAW=('aggregate_loose','physical','full_balanced','phase_graph_coherent','phase_graph_power','pca_phase',
     'interleaved','interleaved_power','interleaved_coherent','velocity_coherent','velocity_power',
     'angle_coherent','angle_power','allan_power','allan_coherent','ma','raw_quartet','lag_cov',
     'frame_first','frame_drift','frame_fixed','frame_exact','frame_second','frame_210','frame_220',
     'point_first','point_drift','point_fixed','point_exact','point_second','point_110','point_210','point_220',
     'unitboth_first','unitboth_drift','unitxy_first','unitxy_drift')
NETS=RAW+AUX+DIAG
SHARED=('aggregate_loose','full_balanced','phase_graph_power','phase_graph_coherent','pca_phase',
        'interleaved_power','interleaved_coherent','interleaved_power_cal','interleaved_coherent_cal',
        'velocity_power','velocity_coherent','velocity_power_cal','velocity_coherent_cal',
        'velocity_power_match','velocity_coherent_match','velocity_power_naive','velocity_coherent_naive',
        'velocity_power_ma','velocity_coherent_ma','ma_ma','angle_coherent','angle_coherent_cal',
        'allan_coherent_cal','raw_quartet','lag_cov_ma','frame_drift_cal','point_drift_cal',
        'unitboth_drift_cal','unitxy_drift_cal','point_110_cal')
ANCHORS=('frame_drift_cal','point_drift_cal','velocity_coherent_cal')
def competitors(name):
    pool=list(SHARED)
    if name.startswith(('point','frame')):
        prefix=name.split('_')[0]+'_'
        pool+=[prefix+k for k in ('exact','drift','second','first','first_cal','fixed_cal','210','220','220_cal')]
    else:pool+=['angle_power','allan_power_cal','ma','ma_naive','lag_cov_naive','velocity_power_cal']
    return tuple(k for k in dict.fromkeys(pool)if k!=name)
FOCUS={}
for anchor in ANCHORS:
    FOCUS[anchor]=('zero',*competitors(anchor),'net_'+anchor)
    FOCUS['net_'+anchor]=tuple('net_'+s for s in competitors(anchor))+(anchor,)
def sample_seed(n,m,j,i):return BASE+100000*(m-2)+10000*SIZES.index(n)+100*j+i
def evaluate(n,m,j,idx,smoke=False,independent=False):
    law,q,noise,kind=CASES[j]
    sign=2*(idx%2)-1
    seed=(2316997000+100*m+idx if smoke else sample_seed(n,m,j,idx))
    u,y,meta=observe_calibration(n,m,q,noise,law,kind,sign,seed,extras=extra)
    direct,nets=estimate(u,y,kind,seed+(INIT_OFFSET if independent else 0),NETS)
    def adjust(x):
        xf=dict(x,**restored(x,meta,m),**calibrations(x,m))
        return {k:v for k,v in xf.items()if k not in DIAG+AUX and k!='frame_110'and k!='frame_110_cal'}
    a=adjust(direct)
    a.update({'net_'+k:v for k,v in adjust(nets).items()})
    for label,rivals in FOCUS.items():
        if label not in a or not set(rivals)<=set(a)or label in rivals or len(set(rivals))!=len(rivals):
            raise ArithmeticError((label,set(rivals)-set(a)))
    truth=model.truth(model.NODES,q,m,sign,law,kind)
    return dict(n=n,m=m,case=j,law=law,q=q,noise=noise,kind=kind,seed=seed,sign=sign,
            **{k:model.MASS@((v-truth)**2)for k,v in a.items()})
def dest(n,m,j,independent=False):
    tag='init'if independent else'study'
    return SAVE/f'exposure_{tag}_{n}_{m}_{j}.npz'
def run(worker=0,total=1,independent=False):
    done=0;SAVE.mkdir(exist_ok=True)
    for n in SIZES:
        for j in range(len(CASES)):
            for m in (2,3,4):
                done+=1
                file=dest(n,m,j,independent)
                if (done-1)%total!=worker or file.exists():continue
                t0=time.perf_counter()
                v=[evaluate(n,m,j,i,independent=independent)for i in range(REPEATS)]
                names=list(v[0])[9:]
                scores=np.array([[r[k]for k in names]for r in v])
                assert np.isfinite(scores).all()and scores.min()>=0. and all(list(r)[9:]==names for r in v)
                archive(file,dict(names=names,risks=scores,seeds=[r['seed']for r in v],
                                  seconds=time.perf_counter()-t0,n=n,m=m,case=j),True)
                print(n,m,j,round(time.perf_counter()-t0,2),flush=True)
def smoke():
    names=None
    for m,j in ((2,0),(3,3),(4,9)):
        t0=time.perf_counter()
        r=evaluate(1024,m,j,1,True)
        if names is None:names=list(r)
        if set(names)!=set(r):raise ArithmeticError(set(names)^set(r))
        print(m,j,len(names)-9,round(time.perf_counter()-t0,2),flush=True)
    print(len(CASES),len(SIZES),REPEATS,{k:len(v)for k,v in FOCUS.items()})
def save_init(scores,duration):
    # The observations match the original run. Retain the network scores
    # required for all prespecified comparisons and check every direct score.
    selected={name for key,v in FOCUS.items()for name in (key,*v)if name.startswith('net_')}
    fields=list(scores[0])
    direct=[x for x in fields[9:]if not x.startswith('net_')]
    records=[x for x in fields[9:]if x in selected]
    if set(records)!=selected:raise ArithmeticError('missing network')
    replay=[]
    with (OUT/'rotorx_exposure_scores.csv').open(encoding='utf8')as src:
        for u,v in zip(scores,csv.DictReader(src),strict=True):
            if any(str(u[x])!=v[x]for x in fields[:9]):raise ArithmeticError('metadata')
            err=max(abs(u[x]-float(v[x]))for x in direct)
            if err>1.e-9:raise ArithmeticError(('direct scores changed',u['seed'],err))
            replay.append(dict(**{x:u[x]for x in fields[:9]},init_seed=u['seed']+INIT_OFFSET,
                         checked=len(direct),error=err,**{x:u[x]for x in records}))
    print('init replay',len(replay),'nnet',len(records),'direct',len(direct),
          'max error',max(x['error']for x in replay),flush=True)
    write('exposure_init_scores',replay)
    write('exposure_init_times',duration)
def report(independent=False):
    means=[];scores=[];duration=[];tests={k:[]for k in FOCUS}
    for n in SIZES:
        for j,(law,q,noise,kind)in enumerate(CASES):
            for m in (2,3,4):
                a=load(dest(n,m,j,independent))
                names=list(a['names']);v=a['risks']
                assert int(a['n'])==n and int(a['m'])==m and int(a['case'])==j
                assert v.shape==(REPEATS,len(names))and len(names)==len(set(names))
                p=dict(n=n,m=m,case=j,law=law,q=q,noise=noise,kind=kind)
                duration.append(dict(**p,seconds=float(a['seconds'])))
                for i,z in enumerate(v):
                    seed=sample_seed(n,m,j,i)
                    assert int(a['seeds'][i])==seed
                    scores.append(dict(**p,seed=seed,sign=2*(i%2)-1,**dict(zip(names,z))))
                for key,x in zip(names,v.T):
                    means.append(dict(**p,key=key,runs=len(x),risk=x.mean(),risk_sd=x.std(ddof=1),
                         median=np.median(x),high=np.quantile(x,.95),risk_plus=x[1::2].mean(),risk_minus=x[::2].mean()))
                for k,alternatives in FOCUS.items():
                    x=v[:,names.index(k)]
                    for other in alternatives:
                        y=v[:,names.index(other)];d=y-x
                        lo,hi=confidence(d);w=int(np.sum(d>0.));l=int(np.sum(d<0.))
                        pval=binomtest(w,w+l).pvalue if w+l else 1.
                        tests[k].append(dict(**p,key=k,other=other,runs=len(x),mean=x.mean(),alt=y.mean(),
                             delta=d.mean(),percent=100.*d.mean()/y.mean(),wins=w,losses=l,
                             lo=lo,hi=hi,p=pval,holm='',direction=''))
    if independent:save_init(scores,duration)
    else:
        for k,v in [('means',means),('scores',scores),('times',duration)]:write('exposure_'+k,v)
    for label,rows in tests.items():
        holm(rows)
        for r in rows:
            s=np.sign(r['wins']-r['losses'])
            r['direction']='uncertain'if r['holm']>=.05 else('discordant'if s*r['delta']<=0. else'win'if s>0 else'loss')
        print(label,len(rows),{k:sum(r['direction']==k for r in rows)for k in ('win','loss','discordant','uncertain')},flush=True)
        if not independent:write('exposure_'+label+'_contrasts',rows)
    # A common sensitivity analysis across all six lists, retaining duplicate
    # reverse-direction comparisons. More conservative than the six primary families.
    allrows=[dict(r)for rows in tests.values()for r in rows]
    holm(allrows)
    accounting=[]
    for k in FOCUS:
        for rival in FOCUS[k]:
            v=[r for r in allrows if r['key']==k and r['other']==rival]
            counts={tag:sum((r['holm']<.05 and r['direction']==tag)for r in v)for tag in ('win','loss','discordant')}
            accounting.append(dict(key=k,other=rival,cases=len(v),**counts,uncertain=len(v)-sum(counts.values()),
                           median_pct=np.median([r['percent']for r in v])))
    write('exposure_init_combined'if independent else'exposure_combined',accounting)
if __name__=='__main__':
    if 'init'in sys.argv:
        args=[k for k in sys.argv[1:]if k!='init']
        if 'report' not in args:run(*map(int,args),independent=True)
        if not args or 'report'in args:report(independent=True)
    elif 'report'in sys.argv:report()
    elif 'smoke'in sys.argv:smoke()
    else:
        run(*map(int,sys.argv[1:]))
        if len(sys.argv)==1:report()
