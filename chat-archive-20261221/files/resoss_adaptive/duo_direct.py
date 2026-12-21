"""Development only. Check the learned head without a fixed sharp working posterior."""
from duo_net import *
def run(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    rows=[]
    for j,(m,u) in enumerate(DEV):
        if j%total!=worker:continue
        tr=read_data(m,u,True,True)
        te=read_data(m,u,False,True)
        ts=time.perf_counter()
        # Compact block: the dev experiment compares direct heads only.
        b=evaluation(te['y'],te['theta'],nodes=14)
        cases=[(k,N,320,32)for k in ('local','local4','hard','teacher','prior','rb','path','heat','wrong','local2')]
        cases+=[(k,n,s,32)for k in ('hard','rb')for n in (4096,8192)for s in (160,320,640)]
        cases+=[(k,N,s,w)for k in ('local4','teacher')for w in (24,48)for s in (260,520)]
        cases+=[(k,n,520,48)for k,n in [('hard',8192),('rb',8192),('local',N),('heat',N)]]
        for key,n,steps,width in cases:
            start=time.perf_counter()
            cfg=fit(tr,key,int(tr['seed'])+5000,n=n,steps=steps,width=width,residual=False,cap=12.,nodes=16)
            elapsed=time.perf_counter()-start
            rows.append(dict(m=m,u=u,key=key,n=n,steps=steps,width=width,seconds=elapsed,
                           **metrics(evaluate(te['y'],cfg,b),te['theta'])))
        save(f'duo_direct_{worker}',rows)
        top=sorted([r for r in rows if r['m']==m and r['u']==u],key=lambda z:-z['gain'])[:4]
        print(m,u,round(time.perf_counter()-ts,2),[(v['key'],v['n'],v['steps'],v['width'],round(v['gain'],6))for v in top],flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
