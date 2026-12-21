"""Compare moment, flow and neural residual supervision. Fixed method specifications."""
from efficiency_plan import *
import efficiency_steingate as sg
import rblinear as rl
import rbnet as rn
import posterior_net as pn
def residual(key='local',n=2048,steps=180,width=24,degree=2,residual=True):
    return ('residual',key,n,steps,width,degree,residual)
def linear(key,n,reg):
    return ('linear',key,n,3,reg)
def flow(key='fm',n=2048,steps=320):
    return ('flow',key,n,steps)
def algorithm(data,spec,seed):
    family,key,n,steps=spec[:4]
    d=select(data,n)
    if family=='linear':
        cfg=rl.train(d,key,reg=spec[4],steps=steps)
    elif family=='residual':
        cfg=rn.fit(d,key,seed,degree=spec[5],residual=spec[6],width=spec[4],
                   steps=steps,scale=2. if spec[6] else 12.)
    elif family=='flow':
        cfg=sg.fit(d,key,seed,steps=steps)
    else:raise KeyError(family)
    cfg.update(family=family,n=n)
    return cfg
def devspec():
    d={}
    for k,n in [('local',2048),('hard',2048),('hard',4096),('hard',8192),
                ('rb',4096),('all',1024),('all',2048),('teacher',2048)]:
        for steps in (90,180,280):
            d[f'{k}{n}s{steps}']=residual(k,n,steps)
    for k in ('heat','joint','prior','untrimmed'):
        d[k]=residual(k)
    for w in (12,32):
        for s in (120,240,320):
            d[f'local{s}w{w}']=residual(steps=s,width=w)
            d[f'direct{s}w{w}']=residual(steps=s,width=w,residual=False)
    for k,n,reg in [('local',2048,.03),('hard',4096,.3),('hard',8192,.1),('rb',4096,.1),('all',1024,.03)]:
        d[f'lin{k}{n}']=linear(k,n,reg)
    for k in ('force_clock/prior3','force_clock/prior0','static','calibrated','cv_path','cv_force_clock'):
        d[k]=flow(k)
    for n,steps in [(2048,240),(4096,240),(8192,320)]:
        d[f'fm{n}']=flow('fm',n,steps)
    return d
def pilot(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    out=[]
    for j,(u,m)in enumerate((u,m)for u in range(3)for m in (3,2,1)):
        if j%total!=worker:continue
        data=read_data(src(m,u,True))
        test=read_data(src(m,u,True),'test')
        s=int(data['seed'])+5000
        ana=float(rn.evaluate(test,None).mean())
        specs=devspec()
        for key in np.random.default_rng(s+21).permutation(list(specs)).tolist():
            t=time.perf_counter()
            cfg=algorithm(data,specs[key],s)
            elapsed=time.perf_counter()-t
            kind=cfg['family']
            if kind=='residual':value=rn.evaluate(test,cfg).mean()
            elif kind=='linear':value=rl.evaluate_linear(test,cfg).mean()
            else:value=pn.assess(test,cfg,nsteps=16)['gain']
            out.append(dict(m=m,u=u,key=key,analytic=ana,value=value,diff=value-ana,seconds=elapsed,
                        second=cfg.get('target_moment',''),check=cfg.get('check','')))
        save(f'efficiency_dev_{worker}',out)
        sel=sorted([z for z in out if z['u']==u and z['m']==m],key=lambda x:-x['diff'])[:5]
        print(m,u,round(ana,4),[(z['key'],round(float(z['diff']),5)) for z in sel],flush=True)
if __name__=='__main__':pilot(*map(int,sys.argv[1:]))
