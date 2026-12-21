"""Replicate the Wisconsin mean force split with per-step exact sample balance.
The paths within a group are deliberately dependent. Each path has the right law.
"""
from checkpoints import (ten,torch,np,force_compare,data,OUT,write,time)
M,B,G,E=21,16,10,40
P=G*M
N=B*M
def orders(r):
    rng=np.random.default_rng(3100260+r)
    # A random permutation in a group, rotated across the members by whole batches.
    pool=np.broadcast_to(np.arange(N,dtype=np.int32),(E,G,N))
    base=rng.permuted(pool,axis=-1).reshape(E,G,M,B)
    q=(np.arange(M)[:,None]+np.arange(M)[None,:])%M
    rr=base[:,:,q,:].transpose(0,2,1,3,4)
    # IID has independent permutations across times, each assigned in disjoint chunks.
    ii=rng.permuted(np.broadcast_to(pool[:,None,:,:],(E,M,G,N)),axis=-1).reshape(E,M,G,M,B)
    ii[:,0]=rr[:,0]
    truth=np.arange(N)
    assert np.all(np.sort(rr.transpose(0,2,3,1,4).reshape(-1,N))==truth)
    for arr in (rr,ii):
        assert np.all(np.sort(arr.reshape(-1,N))==truth)
    return [ten(np.ascontiguousarray(a.reshape(E*M,P,B)),torch.long) for a in (rr,ii)]
if __name__=='__main__':
    rows=[];t=time.perf_counter()
    for r in range(420,428):
        x,y,xt,yt=data(1,r,('x','y','xt','yt'))
        with np.load(OUT/f'branch_1_{r}.npz')as d:
            w,v=[ten(d[k]).expand(P,-1)for k in ('w0','v0')]
        row=force_compare(r,'balanced',x,y,xt,yt,w,v,*orders(r))
        print(r,round(time.perf_counter()-t,1),row['delta_mix'],row['back_sampling'],flush=True)
        assert abs(row['back_sampling'])<2e-7 and abs(row['back_err'])<2e-7
        rows.append(row)
    write('balanced',rows)
