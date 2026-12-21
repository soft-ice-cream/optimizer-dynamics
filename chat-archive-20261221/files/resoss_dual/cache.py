"""Precompute only observable network proposals in fixed batches. Never load gap labels."""
from model import *
from concurrent.futures import ProcessPoolExecutor
import time,sys
SPLITS=('dev0','dev1','cal0','cal1','test0','test1','test2')
def build(pair):
    split,tag=pair
    with np.load(WORK/(split+'.npz')) as f:
        d={k:f[k] for k in ['a','pre','pos']}
        mode=NETS.get(tag,'old')
        if mode in ('two','second'):d['w']=f['w']
        if mode=='repeat':d['dup']=f['dup']
    a,h,p=[d[k] for k in ('a','pre','pos')]
    u=np.empty((len(a),H))
    if tag=='base':
        b0=np.empty_like(u);b=np.empty_like(u);t=np.empty(len(a),int)
    for j in range(0,len(p),128):
        k=slice(j,j+128)
        if tag=='base':
            b0[k],v=raw(a[k],h[k],p[k],['wide273']);u[k]=v[:,0]
            t[k]=legacy_times(a[k],h[k],p[k],b0[k],u[k])
            b[k]=anchor(a[k],h[k],p[k])
        else:
            x,_=batch(d,k,mode)
            u[k]=run_net(x,weight(tag))
    assert np.isfinite(u).all()
    name=WORK/f'obs_{split}_{tag}.npz'
    if tag=='base':np.savez(name,b=b,b0=b0,u=u,t=t)
    else:np.savez(name,u=u)
    return split,tag
if __name__=='__main__':
    names=['base',*NETS]
    if '--watch' not in sys.argv[1:] and len(sys.argv)>1:names=sys.argv[1:]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for tag in names:
            if '--watch' in sys.argv and tag!='base':
                while not (OUT/f'train_{tag}.csv').exists():
                    if time.perf_counter()-start>1800:raise TimeoutError(tag)
                    time.sleep(2)
            list(pool.map(build,[(s,tag) for s in SPLITS]))
            print(tag,round(time.perf_counter()-start,1),flush=True)
