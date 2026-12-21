"""Compute counterfactuals for frozen methods. Open test outcomes only after calibration."""
from offline import statistics
from policy import *
from calibrate import lock
def collect(split):
    lock()
    test=split.startswith('test')
    names=list(config())
    if test:assert set(scales())==set(names)
    obs=read('obs_'+split)
    b,u=obs['b'],obs['u']
    with np.load(WORK/(split+'.npz')) as f:a,h,p=f['a'],f['pre'],f['pos']
    n=len(a)
    t=np.empty((n,len(names)),int);amp=np.empty_like(t,float)
    for j in range(0,n,512):
        k=slice(j,j+512)
        z=decision_features(a[k],h[k],p[k],b[k],u[k])
        for idx,name in enumerate(names):
            t[k,idx],amp[k,idx]=action(a[k],h[k],p[k],b[k],u[k],name,z)
    with np.load(WORK/(split+'.npz')) as f:y=f['y']
    v=statistics(b,u,y,t)
    v[:,:,0]*=amp**2
    v[:,:,1]*=amp
    base=((y-b)**2).mean(1)
    with np.load(ROOT/'controls'/f'{split}.npz') as f:
        np.testing.assert_allclose(f['v'][:,:3],np.column_stack((v[:,0],base)),atol=5e-12,rtol=1.e-10)
    pack={m:v[:,j] for j,m in enumerate(names)}
    if test:
        truth=read('truth'+split[-1])
        clean=truth['clean']
        pack.update(pos=p,cut=truth['cut'],mirror=truth['mirror'],base=base,clean_base=((clean-b)**2).mean(1))
        for idx,m in enumerate(names):
            d=rollout(b,u,t[:,idx],amp[:,idx])
            expected=np.column_stack(((d*d).mean(1),((y-b)*d).mean(1)))
            np.testing.assert_allclose(expected,v[:,idx],atol=1e-11)
            assert (np.maximum(0.,d*(2*b+d)).mean(1)<=.4+1.e-10).all()
            def wrong(g):
                return (d*(g*d-2*(y-b))>0.).sum(1) if g>0. else np.zeros(n)
            pack[m]=np.column_stack((v[:,idx],t[:,idx],amp[:,idx],(d*(clean-b)).mean(1),
                      (d!=0.).sum(1),wrong(scales()[m]['gamma']),wrong(config()[m].get('cap',1.))))
    np.savez_compressed(OUT/f'{split}.npz',**pack)
    print('saved',split,flush=True)
if __name__=='__main__':
    import sys
    which=sys.argv[1]
    assert which in ('cal','test')
    for j in (0,1):collect(which+str(j))
