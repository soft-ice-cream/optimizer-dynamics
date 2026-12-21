"""Fixed cross-system neural controls and primary contrasts."""
from crossdyn_net import *
MAIN='mix:joint/int'
CORE=['mix','mix_large','mix_short','mix:latent','mix:joint/weak','grid','grid144','analytic']
NETWORK=[MAIN,*CORE[:5],'mix:force/int','mix:dynamic/int','mix:reduced/int','mix:joint/prior',
         'mix:joint/fit','mix:force/fit','mix:path/fit','mix:joint/int_long',
         'scale:joint/int','scale','scale_large','scale:latent','exp:joint/int','exp','exp_large',
         'flow:fm','flow:fm_large','flow:path/time','flow:force/time','flow:dynamic/time',
         'flow:joint/time','flow:joint/prior3','mdn','spline']
def network(law):
    return NETWORK+(['mix:trial_joint/int'] if law=='rayleigh' else [])
def names(law):
    return network(law)+['grid','grid144','analytic']
def pairs(law):
    group=[(MAIN,u) for u in CORE]
    group.extend([('scale:joint/int','scale'),('flow:joint/prior3','flow:fm')])
    if law=='rayleigh':group.append((MAIN,'mix:trial_joint/int'))
    else:group.extend([(MAIN,'mix:dynamic/int'),(MAIN,'mix:reduced/int')])
    if law=='duffing':group.append(('flow:joint/time','flow:dynamic/time'))
    return group
def spec(name):
    n=LARGE if name.endswith('_large') else N
    key=name.removesuffix('_large').removesuffix('_short').removesuffix('_long')
    steps=120 if key.startswith('mix') else 320
    if name.endswith('_short'):steps=40
    if name.endswith('_long'):steps=320
    return key,n,steps
def fit_case(law,u):
    import torch
    d=load(path(CACHE,law,u))
    start=seed(law,u)
    assert int(d['seed'])==start and str(d['law'])==law
    s=start+5000
    nets=network(law)
    info=dict(law=law,u=u,seed=start,torch=str(torch.__version__),keys=np.array(nets))
    train=d['train']
    assert 'dynamic_energy' in train and 'base' in train
    assert abs(train['dynamic']-train['dynamic_energy']).max()>1.e-4
    for name in np.random.default_rng(s+2).permutation(nets).tolist():
        key,n,steps=spec(name)
        t=time.perf_counter()
        cfg=fit(select(train,n),key,s,steps=steps)
        cfg['seconds']=time.perf_counter()-t
        info['net'+str(nets.index(name))]=cfg
    dump(path(MODELS,law,u),info)
def restore(law,u):
    d=load(path(MODELS,law,u))
    assert int(d['seed'])==seed(law,u) and list(d['keys'])==network(law)
    model={key:d['net'+str(i)] for i,key in enumerate(d['keys'])}
    for name,cfg in model.items():
        assert (str(cfg['key']),int(cfg['n']),int(cfg['steps']))==spec(str(name))
        assert int(cfg['seed'])==seed(law,u)+5000
    return model
def run():
    import torch
    torch.set_num_threads(1)
    assert sum(len(pairs(law)) for law in LAW)==36
    missing=0
    for law,u in cases(False):
        if path(MODELS,law,u).exists():continue
        if not path(CACHE,law,u).exists():
            missing+=1
            continue
        t=time.perf_counter()
        fit_case(law,u)
        print(law,u,round(time.perf_counter()-t,2),flush=True)
    print('missing caches',missing,flush=True)
if __name__=='__main__':run()
