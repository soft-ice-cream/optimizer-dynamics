"""Tune angular controls and identical no-control architecture on reused pilot data."""
from orbit_net import *
COMMON=['plain','along_microphase','clock_micro','clock_microphase']
def hyper(n):
    return (3,1.) if n==2048 else (5,2.)
def gridset(n):
    J,h=hyper(n)
    return J,[Branch(k,h,r)for k in COMMON for r in (.05,.2,1.,4.,16.)]
def run(device='cuda'):
    import torch
    torch.set_num_threads(1)
    tic=time.perf_counter()
    for r in range(4):
        for k in 'ABCD':
            z=load(orbitfile(k,r));a=z['a'];b=z['b']
            for n in (2048,8192):
                path=ROOT/f'orbit_tune_{k}_{r}_{n}.csv'
                if path.exists():continue
                J,cases=gridset(n)
                rows=[]
                for j,weights in train_mix(a,DESIGNS[k],cases,int(z['s'])+30000,n,J,(60,150,300),device):
                    w=[dict(u,shrink=x)for u in weights for x in (.4,.75,1.)]
                    safe,raw=scoreval(b,w,device,32)
                    for i,m in enumerate(w):
                        rows.append(dict(group=k,r=r,n=n,J=J,key=m['key'],steps=j,penalty=m['alpha'],
                           variation=m['variation'],shrink=m['shrink'],gain=safe[:,i].mean(),raw=raw[:,i].mean()))
                save(path.stem,rows)
                print(k,r,n,round(time.perf_counter()-tic,2),flush=True)
def report():
    from collections import defaultdict
    sel=defaultdict(list);data=[]
    for r in range(4):
        for k in 'ABCD':
            for n in (2048,8192):
                tag=f'orbit_tune_{k}_{r}_{n}'
                if not (ROOT/(tag+'.csv')).exists():continue
                for u in table(tag):
                    data.append(u)
                    sel[(n,u['key'],int(u['steps']),float(u['penalty']),float(u['shrink']))].append(float(u['gain']))
    res=[]
    for (n,key,j,p,h),vals in sel.items():
        J,v=hyper(n)
        res.append(dict(n=n,key=key,steps=j,penalty=p,shrink=h,J=J,variation=v,gain=np.mean(vals),count=len(vals)))
    rows=[]
    for n in (2048,8192):
        for key in COMMON:
            v=[u for u in res if u['key']==key and u['n']==n]
            if v:
                top=max(v,key=lambda u:u['gain'])
                print(top)
                rows.append(top)
    if rows:
        save('orbit_tune_runs',data);save('orbit_tune_means',res);save('orbit_tune_selection',rows)
if __name__=='__main__':
    if 'report' in sys.argv:report()
    else:run(*sys.argv[1:])
