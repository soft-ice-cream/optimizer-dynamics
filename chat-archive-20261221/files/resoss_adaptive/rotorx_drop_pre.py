"""Compute each failed-sensor forecast in isolation; no simultaneous target values enter."""
from rotorx_drop_baselines import *
from rotorx_drop_data import *
DEFAULT=(*PRIMARY_TAGS,*SECONDARY_TAGS,*EXTRA)
def path(tag,m):return CACHE/f'drop_{tag}_{m}.npz'
def one(history,current,m,h,seconds,frequency=None,N=4096,n=0):
    values,details=evaluate(history,current,m,h,seconds,frequency,N,n)
    extra=baselines(*details,m,h)
    X,anchor=context(*details,m,h)
    assert not set(values)&set(extra)
    values.update(extra)
    last=history[:,0,-1,1]/details[3][:,0,1]
    values['hold']=raw_pair(last)
    return dict(**values,context=X,anchor=anchor)
def batch(history,current,m,h,seconds,frequency=None,N=4096,n=0,b=256):
    out=mixed([one(history[sl],current[sl],m,h,seconds,None if frequency is None else tuple(
              z[sl]for z in frequency),N,n)for sl in parts(len(history),b)])
    for k,a in out.items():
        if not np.isfinite(a).all():raise ArithmeticError(k)
        if k not in ('context','anchor')and abs(a[:,0]).max()>1.00001:raise ArithmeticError(k)
    return out
def get(tag,m):
    d=records(tag,m)
    z=load(path(tag,m))
    assert np.array_equal(z.pop('note'),d['note'])and int(z.pop('order'))==m
    assert np.array_equal(z.pop('grid'),GRIDS[tag])
    assert all(np.isfinite(w).all()for w in z.values())
    return d,z
def prep(tag,m):
    if path(tag,m).exists():return
    begin=time.perf_counter()
    d,src=stage(tag,m)
    v=velocity(d['hist'],m)
    freq=tuple(np.repeat(p,4,axis=0)for p in v)
    rows=[];items=[]
    for j,h in enumerate(GRIDS[tag]):
        start=time.perf_counter()
        x,r=observations(d,src,j)
        z=batch(x,r,m,h,DURATION.get(tag,.2),freq)
        s=time.perf_counter()-start
        row=dict(tag=tag,m=m,h=h,n=len(x),seconds=s,models=len(z)-2,
                 max_prediction=max(abs(v[:,1]).max()for k,v in z.items()if k not in ('context','anchor')))
        print(tag,m,h,len(x),round(s,2),flush=True)
        rows.append(row);items.append(z)
    values={k:np.stack([z[k]for z in items],axis=1).reshape(d['n'],4,len(items),*p.shape[1:])
           for k,p in items[0].items()}
    values.update(note=d['note'],order=m,grid=GRIDS[tag])
    archive(path(tag,m),values)
    for r in rows:r['elapsed']=time.perf_counter()-begin
    write(f'drop_prepare_{tag}_{m}',rows)
def run(tags):
    if 'rotor'in tags:prep('rotor',2)
    for m in (2,3,4):
        for tag in tags:prep(tag,m)
if __name__=='__main__':run(sys.argv[1:]or DEFAULT)
