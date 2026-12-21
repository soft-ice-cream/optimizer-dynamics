"""Read-only correction study of the fixed posterior experiment.
Three stages use different Python installations, as in the original protocol.
No stored training source, model, or test score is modified.
"""
from common import *
from scipy.stats import ttest_1samp,binomtest
import hashlib
import posterior_fit as p
from paired_stats import adjust
WHERE=ROOT/'counterexample_models'
PATH='path/time'
ALL='minimum/prior3'
def target_file(m,u):return WHERE/f'labels_{m}_{u}.npz'
def model_file(m,u):return WHERE/f'fits_{m}_{u}.npz'
def candidate_order():
    return [(m,u) for m in (3,1,2) for u in range(p.R)]
def hashfile(q):return hashlib.sha256(q.read_bytes()).hexdigest()
def build_one(m,u):
    import period_tangent_resonant as fast
    import period_tangent_bound as full
    from posterior_gate import coupling
    source=p.src(m,u)
    initial=hashfile(source)
    train=p.select(p.load(source))
    s=p.seed(m,u)
    scores=[];waves=[];saturated=0
    for j in range(0,p.N,256):
        sl=slice(j,j+256)
        data=p.draws(256,p.K,m,s+j//256)
        x=np.random.default_rng(s+1000+j//256).normal(size=256)
        t,dr=coupling(x)
        assert np.array_equal(train['theta'][sl],t) and np.array_equal(train['z'][sl],x)
        y,labels,peak=fast.labels(data,m,t)
        y1,ref=full.generate(data,m,t,mode='all')
        assert np.array_equal(y,y1)
        saturated+=int((peak>4).sum())
        for key,w in [('path',labels['path']),('force',labels['force']),('minimum',ref)]:
            assert np.array_equal(train[key][sl],dr*w),key
        waves.append(y)
        scores.append(dr*labels['force_clock'])
    for k,v in p.pr.features(np.concatenate(waves),m).items():
        np.testing.assert_array_equal(v,train['y'][k])
    new=np.concatenate(scores)
    assert initial==hashfile(source)
    delta=new-train['force_clock']
    p.dump(target_file(m,u),dict(m=m,u=u,seed=s,source=initial,saturated=saturated,
                  new=new,difference=delta,maxd=abs(delta).max(),nchange=(abs(delta)>1.e-10).sum()))
    return int((abs(delta)>1.e-10).sum())
def build():
    WHERE.mkdir(exist_ok=True)
    assert p.identity()==read('posterior_bound_sources')
    for m,u in candidate_order():
        s=build_one(m,u)
        if s or u%6==5:print('built',m,u,s,flush=True)
def difference(a,b):
    return max(float(abs(a[k]-b[k]).max()) for k in ('w0','w1','w2','b0','b1','b2','mean','width','sd'))
def fit_one(m,u):
    cfg=p.load(target_file(m,u))
    source=p.src(m,u)
    assert str(cfg['source'])==hashfile(source)
    train=p.select(p.load(source))
    corrected=dict(train,force_clock=cfg['new'])
    original=p.get_models(m,u)
    seed=p.seed(m,u)+5000
    pairs={}
    for name in (p.METHOD,PATH,ALL):
        key,n,steps,cap=p.spec(name)
        assert n==p.N
        rerun=p.pn.fit(train,key,seed,steps=steps,cap=cap)
        error=difference(rerun,original[name])
        pairs['delta_'+str(p.NAMES.index(name))]=error
        if error!=0.:raise AssertionError((m,u,name,'old weights mismatch',error))
    key,n,steps,cap=p.spec(p.METHOD)
    revised=p.pn.fit(corrected,key,seed,steps=steps,cap=cap)
    perm=p.pn.prepare(train,steps,128,seed+1)
    baseline=p.pn.targets(train,*perm,key)
    alternate=p.pn.targets(corrected,*perm,key)
    changed=(baseline.astype(np.float32)!=alternate.astype(np.float32))
    delta=difference(original[p.METHOD],revised)
    if not changed.any():assert delta==0.
    rows=np.unique(perm[-1][changed])
    p.dump(model_file(m,u),dict(m=m,u=u,seed=seed,revised=revised,dw=delta,
                changed=int(changed.sum()),records=len(rows),nchange=int(cfg['nchange']),
                maxd=float(cfg['maxd']),saturated=int(cfg['saturated']),
                target_diff=float(abs(baseline-alternate).max()),**pairs))
    return int(changed.sum()),delta
def fit():
    import torch
    torch.set_num_threads(1)
    for m,u in candidate_order():
        cnt,diff=fit_one(m,u)
        if cnt or u%6==5:print('fit',m,u,cnt,diff,flush=True)
def evaluate():
    import posterior_score as ss
    stats=[];cross=[]
    for m,u in candidate_order():
        trace=p.load(model_file(m,u))
        assert int(trace['seed'])==p.seed(m,u)+5000
        test=p.select(p.load(p.src(m,u)),test=True)
        stored=p.load(p.outputs(m,u))
        assert list(stored['names'])==p.NAMES
        models=p.get_models(m,u)
        index=p.NAMES.index(p.METHOD)
        # Re-evaluate corrected primary on every held-out record. The old primary
        # is recomputed if its weights differ, otherwise the new run rechecks both.
        result,err=ss.evaluate(test,trace['revised'])
        old=result if float(trace['dw'])==0. else ss.evaluate(test,models[p.METHOD])[0]
        legacy=ss.metrics(old,test['theta'])
        np.testing.assert_array_equal(legacy,stored['stat'][index])
        corrected=ss.metrics(result,test['theta'])
        row=dict(m=m,u=u,seed=p.seed(m,u),n=p.N,test=p.TEST,
             **{k:float(trace[k]) for k in trace if k not in ['m','u','seed','revised']},
             maxgain=float(abs(result[:,0]-old[:,0]).max()),
             maxpit=float(abs(result[:,1]-old[:,1]).max()),
             maxmean=float(abs(result[:,2]-old[:,2]).max()),mind=float(err[4]),
             **{k:float(a) for k,a in zip(ss.METRICS,corrected)},
             **{'delta_'+k:float(a) for k,a in zip(ss.METRICS,corrected-legacy)})
        stats.append(row)
        for key in p.CONTROL:
            j=p.NAMES.index(key)
            cross.append(dict(m=m,u=u,other=key,old=float(legacy[0]-stored['stat'][j,0]),
                              new=float(corrected[0]-stored['stat'][j,0])))
        if row['dw'] or u%6==5:print('scored',m,u,row['delta_gain'],row['dw'],flush=True)
    save('counterexample_sensitivity',stats)
    save('counterexample_sensitive_gains',cross)
    pairs=[]
    baseline={(int(t['m']),t['other']):t for t in table('posterior_comparison') if t['primary']=='1'}
    for m in (1,2,3):
        for key in p.CONTROL:
            a=np.array([[r['old'],r['new']] for r in cross if r['m']==m and r['other']==key])
            assert a.shape==(p.R,2)
            x=a[:,1]
            b=baseline[m,key]
            assert abs(float(b['mean'])-a[:,0].mean())<1.e-12
            mu,lo,hi=ci(x)
            pairs.append(dict(m=m,other=key,old=float(b['mean']),new=mu,lo=lo,hi=hi,
                     delta=float((a[:,1]-a[:,0]).mean()),wins=int((x>0).sum()),
                     p=ttest_1samp(x,0.).pvalue,sign=binomtest(int((x>0).sum()),int((x!=0).sum())).pvalue,
                     primary=True,old_holm=float(b['holm']),holm=''))
    assert adjust(pairs)==27
    save('counterexample_sensitive_tests',pairs)
    print('changed weights',sum(r['dw']>0 for r in stats))
    print('positive',sum(r['holm']<.05 and r['new']>0 for r in pairs),
          'negative',sum(r['holm']<.05 and r['new']<0 for r in pairs))
    for k in (1,2,3):
        q=[r for r in stats if r['m']==k]
        print(k,'mean change',np.mean([r['delta_gain'] for r in q]),
               'max abs change',max(abs(r['delta_gain']) for r in q))
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Pass build, fit, or evaluate')
    {'build':build,'fit':fit,'evaluate':evaluate}[sys.argv[1]]()
