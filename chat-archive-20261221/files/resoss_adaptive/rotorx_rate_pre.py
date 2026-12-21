"""End-aligned time experiments. Observable calculations only."""
import rotorx_tangent_data as tangent
from rotorx_tangent import *
from rotorx_rate_data import DURATION,observed
MAPPING={'d05':'short','rotor':'rotor','far':'far','tail':'tail'}
GRIDS={k:HORIZONS for k in DURATION}
GRIDS.update({k:tangent.GRIDS[k]for k in ('rotor','far','tail')})
def sample(tag,m,truth=False):
    if tag in DURATION:return observed(tag,m,truth)
    return tangent.sample(tag,m,truth)
def path(tag,m):
    return CACHE/f'rate_inputs_{tag}_{m}.npz'
def reuse(a,h,r,m,gap):
    if 'temperature'in a and 'precision'in a:return a
    for refine,N,limit in ((False,4096,29.),(True,8192,35.)):
        pick=a['refine']==refine
        if not pick.any():continue
        out=evaluate(h[pick],r[pick],m,gap,N=N,limit=limit,methods=())
        assert np.array_equal(out['active'],a['active'][pick])
        for k in ('temperature','precision'):
            if k not in a:a[k]=np.full(len(h),np.nan+1j*np.nan)
            a[k][pick]=out[k]
    return a
def prep(tag,m):
    d=sample(tag,m)
    old=tangent.get(MAPPING[tag],m)if tag in MAPPING else None
    rows=[];batch=[]
    for j,gap in enumerate(GRIDS[tag]):
        start=time.perf_counter()
        h,r=tangent.observations(tag,m,j,d)
        if old is not None:
            a={k:v[:,j]for k,v in old.items()if k!='features'}
            vals=reuse(a,h,r,m,gap)
        else:vals=accurate(h,r,m,gap)
        assert all(np.isfinite(x).all()for x in vals.values())
        batch.append(vals)
        line=dict(tag=tag,m=m,j=j,gap=gap,n=len(h),active=vals['active'].mean(),missing=vals['missing'].max(),
                  refine=int(vals['refine'].sum()),before=vals['init_invariant'].max(),
                  after=vals['invariant'].max(),seconds=time.perf_counter()-start)
        print(tag,m,j,round(line['seconds'],1),flush=True);rows.append(line)
    v={k:np.stack([part[k]for part in batch],axis=1)for k in batch[0]}
    v.update(obs_id=d['note'],obs_sensor=d['sensor'],grid=GRIDS[tag])
    archive(path(tag,m),v)
    write(f'rate_data_{tag}{m}',rows)
def get(tag,m):
    d=sample(tag,m)
    b=load(path(tag,m))
    assert np.array_equal(d['note'],b.pop('obs_id')) and np.array_equal(d['sensor'],b.pop('obs_sensor'))
    assert np.array_equal(GRIDS[tag],b.pop('grid'))
    assert b['base'].shape==(len(d['note']),len(GRIDS[tag]))
    return b
def job(worker=0,total=1):
    jobs=[(tag,m)for tag in ('rotor','d10','d30','d15','d25','d20','d05','far','tail')for m in (2,3,4)]
    for tag,m in jobs[worker::total]:
        if path(tag,m).exists():continue
        prep(tag,m)
if __name__=='__main__':job(*map(int,sys.argv[1:]))
