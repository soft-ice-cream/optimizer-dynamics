"""Cache only observable predictions for later calibration and held-out tests."""
from policy import *
def run(name):
    with np.load(WORK/(name+'.npz')) as f:a,h,p=f['a'],f['pre'],f['pos']
    b=np.empty((len(p),H));u=np.empty_like(b)
    for i in range(0,len(a),128):
        k=slice(i,i+128)
        b[k],u[k]=propose(a[k],h[k],p[k])
    np.savez(WORK/f'obs_{name}.npz',b=b,u=u)
    print(name,b.shape,flush=True)
if __name__=='__main__':
    for name in EVAL:run(name)
