"""Independent pilot before freezing the student and stopping rule."""
from crossdyn_net import *
from crossdyn_base import reference,correct,check
def build():
    check()
    for law,u in cases(True):
        f=path(CACHE,law,u,True)
        d=load(f)
        if 'base'in d['train']:continue
        t=time.perf_counter()
        d['train']['base']=reference(d['train']['obs'],law).astype(np.float32)
        test=d['test']
        test['base'],test['left'],test['at']=reference(test['obs'],law,test['theta'])
        dump(f,d)
        print(law,u,round(time.perf_counter()-t,2),flush=True)
def train():
    import torch
    torch.set_num_threads(1)
    rows=[]
    for law,u in cases(True):
        d=load(path(CACHE,law,u,True))
        test=d['test']
        full=tuple(test[k] for k in ('base','left','at'))
        gain=correct(test['theta'],full,np.zeros((len(test['theta']),2)))[:,0].mean()
        rows.append(dict(law=law,u=u,key='grid',n=0,steps=0,score=gain))
        for steps in (40,120,320):
            for key in ('mix','mix:latent','mix:joint/int','mix:joint/weak','scale:joint/int','scale:latent'):
                cfg=fit(select(d['train'],N),key,int(d['seed'])+5000,steps=steps)
                res=pilot_score(test,cfg)
                rows.append(dict(law=law,u=u,key=key,n=N,steps=steps,score=res['gain']))
        save('crossdyn_mix_dev',rows)
        print(law,u,'grid',round(gain,6),'best',[(q['key'],q['steps'],round(q['score'],6))for q in sorted(rows[-19:],key=lambda x:-x['score'])[:3]],flush=True)
if __name__=='__main__':
    if '--train' in sys.argv:train()
    else:build()
