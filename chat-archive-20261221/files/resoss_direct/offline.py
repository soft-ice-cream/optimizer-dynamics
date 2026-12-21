"""Generate complete-record action costs on learning/development data only."""
from policy import *
import numba as nb
nb.set_num_threads(min(6,nb.config.NUMBA_NUM_THREADS))
@nb.njit(cache=True,parallel=True)
def statistics(b,u,y,starts):
    # Exact forward simulation of the previous causal energy constraints for every start.
    n,k=starts.shape
    out=np.zeros((n,k,2))
    for i in nb.prange(n):
        for j in range(k):
            left=.25*H;energy=.40*H
            q=0.;r=0.
            for t in range(starts[i,j],H):
                v=b[i,t]
                c=np.sqrt(max(left,0.))
                radius=np.sqrt(v*v+max(energy,0.))
                d=min(max(u[i,t],-c,-radius-v),c,radius-v)
                left-=d*d
                energy-=max(0.,d*(d+2*v))
                q+=d*d
                r+=d*(y[i,t]-v)
            out[i,j,0]=q/H
            out[i,j,1]=r/H
    return out

def threshold_starts(u):
    starts=[]
    for level in BASE_THRESH:
        hit=np.abs(u)>level
        starts.append(np.where(hit.any(1),hit.argmax(1),H))
    return np.stack(starts,axis=1)

def prepare(split):
    assert split in ('dev0','dev1','learn0','learn1')
    d=read(split)
    a,h,p,y=(d[k] for k in ('a','pre','pos','y'))
    b=np.empty_like(y);u=np.empty_like(y)
    for j in range(0,len(p),128):
        sl=slice(j,j+128)
        b[sl],u[sl]=propose(a[sl],h[sl],p[sl])
    z=np.vstack([decision_features(a[k:k+512],h[k:k+512],p[k:k+512],b[k:k+512],u[k:k+512])
                 for k in range(0,len(a),512)])
    times=np.tile(TIMES,(len(b),1))
    v=statistics(b,u,y,times)
    w=statistics(b,u,y,threshold_starts(u))
    np.savez(WORK/f'off_{split}.npz',z=z,v=v,base=((y-b)**2).mean(1),w=w)
    print('prepared',split,z.shape,flush=True)

if __name__=='__main__':
    import sys
    for split in sys.argv[1:] or ['learn0','learn1','dev0','dev1']:prepare(split)
