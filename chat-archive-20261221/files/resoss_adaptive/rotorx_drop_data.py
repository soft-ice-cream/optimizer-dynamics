"""One-channel dropout arrays. Keep the three peer slots physically separate."""
from rotorx_multi_pre import records,PRIMARY_TAGS,SECONDARY_TAGS,EXTRA,SCHEDULE,GRIDS,DURATION
from rotorx_rate_data import location
from rotorx_time_data import file as time_file
from rotorx_core import *
ORDER=np.array([[s]+[k for k in range(4)if s!=k] for s in range(4)])
assert np.all(ORDER[:,0]==np.arange(4))and np.all(np.sort(ORDER,axis=1)==np.arange(4))
def current_peer_source(tag,m,d):
    """Rows used as peer values, before masking by missing sensor index."""
    x=d['ref'];n=len(x)
    if tag=='rotor':
        y=load(SRC/f'rotor{m}.npz')['z'][:,T,1]
    else:
        if tag=='d05':p=time_file('short_labels')
        elif tag=='tail':p=time_file('tail_labels')
        else:p=location(tag,True)
        data=load(p)
        check=load(SRC/'rotor2.npz')
        assert np.array_equal(check['note'][data['index']].reshape(-1,4)[:,0],d['note'])
        assert np.all(check['sensor'][data['index']].reshape(-1,4)==np.arange(4))
        y=data['target'][:,:,m-2]
    y=y.reshape(n,4,len(GRIDS[tag])).astype(complex)
    return np.stack([x,y],axis=3)
def observations(d,source,j):
    # Each single invocation then receives only channels 1,2,3 of that row.
    # No normalization may use source values before this indexing operation.
    x=d['hist'][:,ORDER].reshape(-1,4,H,2)
    observed=source[:,ORDER[:,1:],j,:].reshape(-1,3,2)
    return x,observed
def truth(tag,m):
    d=records(tag,m)
    y=current_peer_source(tag,m,d)[:,:,:,1]
    scale=rms(d['hist'][:,:,:,1],2)
    assert np.min(scale)>0.
    d.update(truth=y,scale=scale,unit=unit(y),normalized=y/scale[:,:,None])
    assert np.array_equal(d['unit'],records(tag,m,True)['target'])
    return d
def stage(tag,m):
    d=records(tag,m)
    src=current_peer_source(tag,m,d)
    return d,src
def verify():
    rows=[]
    for tag in SCHEDULE:
        for m in (2,3,4):
            d,u=stage(tag,m)
            truth(tag,m)
            n=len(u)
            for j,h in enumerate(GRIDS[tag]):
                a,b=observations(d,u,j)
                for s in range(4):
                    x=u.copy()
                    x[:,s,j,:]=1.e4+3.j
                    for k in range(len(GRIDS[tag])):
                        if k!=j:x[:,:,k,:]=2.e4+4.j
                    aa,bb=observations(d,x,j)
                    assert np.array_equal(a,aa)
                    assert np.array_equal(bb[s::4],b[s::4])
                    for p in range(4):
                        if p!=s:assert np.all(np.any(bb[p::4]!=b[p::4],axis=(1,2)))
                assert np.array_equal(a[::4],d['hist'])
                rows.append(dict(tag=tag,m=m,h=h,records=n,perturbed=4*n,same=1))
    write('drop_mask',rows)
    print('current masks',len(rows),sum(r['perturbed']for r in rows),flush=True)
if __name__=='__main__':verify()
