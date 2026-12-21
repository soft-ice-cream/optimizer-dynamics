"""Observable-only phase tangents with frozen quadrature checks."""
from rotorx_tangent import *
from rotorx_time_data import records
from rotorx_teacher_data import FAR_LABEL,far_observed
GRIDS=dict(rotor=HORIZONS,tail=HORIZONS[:3],short=HORIZONS,far=(8,8))
def sample(tag,m,truth=False):
    if tag=='rotor':return data('rotor'+str(m),truth)
    if tag in ('tail','short'):return records(tag,m,truth)
    if tag!='far':raise KeyError(tag)
    d=data('rotor'+str(m),False)
    del d['hist'];del d['ref']
    if truth:
        y=load(FAR_LABEL)
        d['target']=unit(np.column_stack([y[k][:,m-2]for k in ('y0','y1')]).astype(complex))
    return d
def observations(tag,m,j,d=None):
    if tag=='far':
        hist,ref=far_observed(m,j)
        return hist,ref[:,-1]
    if d is None:d=sample(tag,m)
    return d['hist'],d['ref'][:,j]
def spec(tag,m):
    if tag=='far':
        return np.concatenate([load(CACHE/f'far{m}_{j}.npz')['spec']for j in range(2)],axis=1)
    with np.load(CACHE/f'{tag}{m}.npz',allow_pickle=False)as f:return f['spec'][:,:len(GRIDS[tag])]
def make_basis(hist,ref,m,base,sp):
    x,y=unit(hist).transpose(2,0,1)
    transfer=(y*x.conj()**m).mean(1)*unit(ref)**m
    a=1.-abs(base)**2
    return np.column_stack([base,base*a,base*a**2,y[:,-1]-base,transfer-base,
                    sp[:,0]-base,sp[:,2]-base,sp[:,3]-base])
def path(tag,m):return CACHE/f'tangent_{tag}{m}.npz'
def prep(tag,m):
    d=sample(tag,m)
    sp=spec(tag,m).astype(complex)
    rows=[]
    batch=[]
    for j,gap in enumerate(GRIDS[tag]):
        start=time.perf_counter()
        h,r=observations(tag,m,j,d)
        vals=accurate(h,r,m,gap)
        vals['features']=make_basis(h,r,m,vals['base'],sp[:,j])
        batch.append(vals)
        line=dict(tag=tag,m=m,j=j,gap=gap,n=len(h),active=vals['active'].mean(),missing=vals['missing'].max(),
                  refine=int(vals['refine'].sum()),before=vals['init_invariant'].max(),
                  after=vals['invariant'].max(),seconds=time.perf_counter()-start)
        print(line,flush=True);rows.append(line)
    v={k:np.stack([part[k]for part in batch],axis=1)for k in batch[0]}
    v.update(obs_id=d['note'],obs_sensor=d['sensor'],grid=GRIDS[tag])
    archive(path(tag,m),v)
    write(f'tangent_data_{tag}{m}',rows)
def get(tag,m):
    d=sample(tag,m)
    b=load(path(tag,m))
    assert np.array_equal(d['note'],b.pop('obs_id')) and np.array_equal(d['sensor'],b.pop('obs_sensor'))
    assert np.array_equal(GRIDS[tag],b.pop('grid'))
    assert b['base'].shape==(len(d['note']),len(GRIDS[tag]))
    return b
def job(worker=0,total=1):
    jobs=[(tag,m)for tag in GRIDS for m in (2,3,4)]
    for tag,m in jobs[worker::total]:
        if path(tag,m).exists():continue
        prep(tag,m)
if __name__=='__main__':job(*map(int,sys.argv[1:]))
