"""Fresh confirmation of independently tuned full and frozen-posterior training."""
from phasepilot import *
from phaseform import KEYS as ORIGINAL
CASES=[(k,r)for r in range(20)for k in 'ABCD']
def seed(k,r):return 3900000000+1000000*'ABCD'.index(k)+40000*r
def dat(k,r):return ROOT/'phasefast_cache'/f'data_{k}_{r:02d}.npz'
def model(k,r):return ROOT/'phasefast_models'/f'model_{k}_{r:02d}.npz'
def scores(k,r):return ROOT/'phasefast_scores'/f'score_{k}_{r:02d}.npz'
def name(n,em,key):return str(n)+'_'+('em_'if em else 'ml_')+key
KEY='clock_microphase'
def generate(k,r):
    if dat(k,r).exists():return
    s=seed(k,r);d=DESIGNS[k]
    tic=time.perf_counter()
    a,p=generation(d,s)
    dump(dat(k,r),dict(seed=s,a=a,p=p,elapsed=time.perf_counter()-tic))
def tuneconfig(n,em,group='main'):
    opt=[u for u in table('phasepilot_selection')if u['group']==group and int(u['em'])==int(em)and int(u['n'])==n]
    args={u['method']:(int(u['steps']),float(u['penalty']),float(u['shrink'])) for u in opt}
    assert set(args)==set(NAMES)
    return args
def train_trial(k,r,device='cuda'):
    if model(k,r).exists()or not dat(k,r).exists():return
    h=load(dat(k,r));s=seed(k,r);d=DESIGNS[k]
    assert int(h['seed'])==s
    params={'seed':s,'mass':h['p']['discard'].max()}
    log=[]
    for n in BUDGET:
        for em in (False,True):
            c=tuneconfig(n,em)
            times=set(v[0]for v in c.values())
            cases=[(key,c[key][1])for key in NAMES]
            t=time.perf_counter()
            for j,w in train_grid(h['a'],h['p'],d,choose_cfg(n),cases,s+30000,em,device,times):
                for q in w:
                    m=q['method'];step,pen,shrink=c[m]
                    if step==j:
                        k1=name(n,em,m)
                        params[k1]=dict(q,shrink=shrink)
                        log.append(dict(group=k,r=r,n=n,model=k1,penalty=pen,shrink=shrink,steps=step,
                            elapsed_batch=time.perf_counter()-t,export=q['export'],distinct=q['distinct']))
    assert len(log)==20
    save(f'phasefast_training_{k}_{r:02d}',log)
    dump(model(k,r),params)
def evaluation(k,r):
    if scores(k,r).exists()or not model(k,r).exists():return
    tic=time.perf_counter()
    h=load(dat(k,r));w=load(model(k,r))
    d=DESIGNS[k];s=seed(k,r)
    assert int(h['seed'])==int(w['seed'])==s
    b=holdout(d,s)
    pred={'anchor':np.zeros((len(b['z']),14))}
    for n in BUDGET:
        for em in (False,True):
            for m in NAMES:
                tag=name(n,em,m)
                pred['MLE_'+tag]=decision(b,w[tag])
        pred[str(n)+'_ridge']=fit_ridge(h['a'],b,n,['microphase'],.03)['microphase']
    keys,raw,cl=score(b,d,pred,mesh(d),9.,False)
    safe=guarded(raw,b['end'])
    idx=np.unique(np.r_[np.arange(16),raw[:,:,0].min(1).argmin()])
    _,z,_=score({k:v[idx]for k,v in b.items()},d,{k:v[idx]for k,v in pred.items()},2*mesh(d),11.,False)
    num=abs(guarded(z,b['end'][idx])-safe[idx]).max(axis=(0,1))
    assert np.isfinite(raw).all()
    dump(scores(k,r),dict(seed=s,keys=np.array([label(v)for v in keys]),elapsed=time.perf_counter()-tic,
            raw=raw.reshape(64,-1,len(keys)).mean(1),safe=safe.reshape(64,-1,len(keys)).mean(1),
            gap=(safe-safe[:,:,:1]).astype(np.float32),peak=b['peak'],numeric=num,raw_numeric=abs(z-raw[idx]).max((0,1)),
            count=len(b['z']),cl=cl.mean(0),mass=float(w['mass'])))
def study(what,worker=0,total=1,start=0,last=80):
    if what=='train':
        import torch
        torch.set_num_threads(1)
        print(torch.cuda.get_device_name(),flush=True)
    fn={'data':generate,'train':train_trial,'test':evaluation}[what]
    t=time.perf_counter()
    for i,(k,r)in enumerate(CASES):
        if i%total==worker and start<=i<last:
            fn(k,r)
            print(what,i,k,r,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':study(sys.argv[1],*map(int,sys.argv[2:]))
