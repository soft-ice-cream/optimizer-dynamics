"""More serious controls for the one-dimensional posterior, no new test seeds."""
from posterior_net import *
def options():
    for j in (2,4):
        for k in ('',':path:global',':force:global',':force_clock:global',':force_clock',':minimum'):
            yield f'exp{j}'+k,2048,320
    for method in ['fm','path/time','force_clock/prior3','exp2','exp2:force_clock','mdn']:
        yield method,2048,140
        yield method,2048,640
def extra():
    import torch
    torch.set_num_threads(1)
    rows=[]
    for m in (1,2,3):
        test=load(devfile(m,'hold'))
        for u in (0,1,2):
            train=load(devfile(m,u))
            for k,n,steps in options():
                start=time.perf_counter()
                cfg=fit(train,k,int(train['seed'])+5000,steps=steps)
                dt=time.perf_counter()-start
                evals=assess(test,cfg)
                rows.append(dict(m=m,u=u,key=k,steps=steps,n=n,seconds=dt,**evals))
            save('posterior_more_dev',rows)
            print(m,u,flush=True)
if __name__=='__main__':extra()
