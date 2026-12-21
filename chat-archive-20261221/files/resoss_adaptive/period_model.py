"""Joint score training. Inference is NumPy only and never receives simulator latents."""
from period_plan import *
import period_nn as nn
def setup(name):
    key=name.split('_skip')[0]
    opts={'fair':True,'theta':THETA,'correction':float('_skip'in name)}
    if name.endswith('_ce'):
        opts['objective']='cross_entropy'
        key=key.split('_ce')[0]
    if name.endswith('_info'):
        key=key[:-5]
        opts['objective']='information'
    return key,opts
def linear(train,order):
    cfg,f,gram=pr.linear_context(train['y'],order,ridge=.03)
    p=pr.fixed_map(train['p'],cfg,order)
    q=pr.fixed_map(train['n'],cfg,order)
    derivative=(p-q)/(2*THETA) if order==1 else (p+q-2*f)/THETA**2
    B=f.T@train['smooth'][:,order-1]/len(f)
    return dict(cfg,smooth=np.linalg.solve(gram,B),paired=np.linalg.solve(gram,derivative.mean(0)))
def fit_case(m,u):
    import torch
    torch.set_num_threads(1)
    data=load(trainfile(m,u))
    assert int(data['seed'])==seed(m,u)
    values={'m':m,'u':u,'seed':seed(m,u)+500,'torch':str(torch.__version__),'counts':np.array([TRAIN,K])}
    # Change wall-clock order but keep initialization and mini-batch draws shared.
    order=np.random.default_rng(seed(m,u)+501).permutation(NEURAL).tolist()
    for name in order:
        key,opts=setup(name)
        t=time.perf_counter()
        cfg=nn.fit(data,m,key,seed(m,u)+500,**opts)
        cfg['fit_time']=time.perf_counter()-t
        values[name]=cfg
    values['r1']=linear(data,1);values['r2']=linear(data,2)
    dump(modelfile(m,u),values)
    x={k:v[:96]for k,v in data['y'].items()}
    pred=scores(x,load(modelfile(m,u)))
    assert pred.shape==(96,len(ALL),2) and np.isfinite(pred).all()
def scores(x,models):
    result={k:nn.predict(x,models[k])for k in NEURAL}
    result.update(analytic=x['analytic'],radial=x['radial'])
    out={a:[]for a in ('smooth','paired')}
    for j in (1,2):
        cv=models['r'+str(j)]
        f=pr.fixed_map(x,cv,j)
        for a in out:out[a].append(f@cv[a])
    for a in out:result['ridge_'+a]=np.column_stack(out[a])
    z=np.stack([result[k]for k in ALL],axis=1)
    if not np.isfinite(z).all():raise ArithmeticError('Nonfinite model output')
    return z
def run(worker=0,total=1):
    import torch
    assert 0<=worker<total
    for i,(m,u) in enumerate(CASES):
        if i%total!=worker or modelfile(m,u).exists():continue
        if not trainfile(m,u).exists():
            print('Training features not yet available for',m,u,flush=True)
            continue
        start=time.perf_counter()
        fit_case(m,u)
        print(m,u,'seconds',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
