"""Compare same-sample improvements against the upgraded observation-only posterior."""
from twogain_net import *
import twogain_band as band
def updated(m,u,train=True):
    z=read(m,u,train)
    x=load(ROOT/'twogain_cache'/f'band_{m}_{u}_{int(train)}.npz')
    z['y']=band.adjust(dict(z['y'],**x))
    if train:
        a=load(ROOT/'twogain_cache'/f'flow_{m}_{u}.npz')
        for k,v in a.items():z['label_'+k]=v
    return z
def run(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    out=[]
    for j,(m,u)in enumerate(DEVS):
        if j%total!=worker:continue
        start=time.perf_counter()
        tr=updated(m,u)
        te=updated(m,u,False)
        s=seed(m,u)+5000
        t=te['theta'][:4096]
        settings=[
          ('all_both',{}),('all_flow',{}),('all_band',{}),('all_start',{}),
          ('reducedH',{}),('light_joint',{}),('light_heat',{}),('local4',{}),('rb',{}),('hard',{}),
          ('hard',dict(n=LARGE,steps=180)),('rb',dict(n=LARGE,steps=300)),
          ('all_both',dict(steps=96)),('all_both',dict(steps=320,width=24)),
          ('all_both',dict(steps=150,lr=.001)),('light_joint',dict(steps=150,lr=.001)),
          ('rb',dict(n=LARGE,steps=150,lr=.001)),('hard',dict(n=LARGE,steps=150,lr=.001))]
        for limit in (48.,0.):
            v=db.pick(variants(te,'new',limit),slice(len(t)))
            mods=dict(analytic=None)
            if limit>0:
                for k,opt in settings:
                    key=k+str(opt.get('n',N))+'_'+str(opt.get('steps',180))
                    mods[key]=fit(tr,s,k,limit=limit,**opt)
            f=variants(tr,'new',limit)
            other=nt.solve_case(dict(tr,y=f),N,[('C4','local4',.015),('joint','light_joint',.015),('IC','all_both',.015),('smallIC','all_both',.05)])
            mods.update(other)
            o=evaluate(v,t,mods)
            for k,val in o.items():
                out.append(dict(m=m,u=u,limit=limit,key=k,**dn.metrics(val,t)))
        print(m,u,round(time.perf_counter()-start,2),flush=True)
        save(f'twogain_second_{worker}',out)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
