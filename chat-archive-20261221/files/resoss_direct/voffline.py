"""Causal actions optimised on the same records as in study one. New dev records."""
from offline import statistics
from vpolicy import *
TH=np.array([.30,.325,.35,.375,.40,.425,.45,.50,.55,.60])
def prepare(name):
    assert name in ('learn0','learn1','vdev0','vdev1')
    d=read(name)
    a,h,p,y=(d[k] for k in ('a','pre','pos','y'))
    if name.startswith('learn'):
        x=read('off_'+name)
        z=x['z']
        b=np.empty_like(y);u=np.empty_like(y)
        for j in range(0,len(p),128):
            r=slice(j,j+128)
            b[r],u[r]=propose(a[r],h[r],p[r])
    else:
        obs=read('obs_'+name)
        b,u=obs['b'],obs['u']
        z=np.vstack([decision_features(a[j:j+512],h[j:j+512],p[j:j+512],b[j:j+512],u[j:j+512]) for j in range(0,len(p),512)])
    ix=np.tile(TIMES,(len(p),1))
    if name.startswith('v'):
        others=[]
        for threshold in TH:
            hit=np.abs(u)>threshold
            others.append(np.where(hit.any(1),hit.argmax(1),H))
        ix=np.column_stack((ix,*others))
    vals=np.stack([statistics(b,u*k,y,ix) for k in GAINS],axis=2)
    if name.startswith('learn'):np.testing.assert_allclose(vals[:,:,1],x['v'],atol=1e-10)
    np.savez(WORK/f'grid_{name}.npz',z=z,v=vals)
    print('grid',name,vals.shape,flush=True)
if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or ['learn0','learn1','vdev0','vdev1']:prepare(name)
