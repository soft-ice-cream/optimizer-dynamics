"""Evaluate learned-velocity models using only each record's own test-fold prior."""
from rotorx_prior import *
import rotorx_rate_pre as rate
from rotorx_tangent_data import observations
KEYS=('base','temperature','precision',*[name+'_g'+k for name in PRIMARY for k in ('x','y','c')])
def filename(tag,m):return CACHE/f'prior_inputs_{tag}_{m}.npz'
def active_rows(tag,m):
    d=rate.sample(tag,m)
    train=data('rotor2')
    order=np.unique(train['ids'])
    fold=np.searchsorted(order,d['ids'])
    assert np.array_equal(order[fold],d['ids'])
    return d,fold
def evaluate_test(hist,ref,m,gap,step,fold,fine):
    n=len(hist);z={k:np.empty(n,complex)for k in KEYS}
    miss=0.
    for j,N in enumerate((4096,8192)):
        idx=fine==bool(j)
        if not np.any(idx):continue
        p=bank(step,N),fold[idx]
        calc=evaluate(hist[idx],ref[idx],m,gap,N=N,limit=30.+5.*j,prior=p)
        for k in KEYS:z[k][idx]=calc[k]
        miss=max(miss,float(calc['missing'].max()))
    return z,miss
def prep(tag,m):
    d,fold=active_rows(tag,m)
    with np.load(rate.path(tag,m),allow_pickle=False)as f:fine=f['refine']
    step=rate.DURATION.get(tag,.2)
    rows=[];batch=[]
    for j,gap in enumerate(rate.GRIDS[tag]):
        start=time.perf_counter()
        h,r=observations(tag,m,j,d)
        vals,miss=evaluate_test(h,r,m,gap,step,fold,fine[:,j])
        assert all(np.isfinite(x).all()for x in vals.values())
        # Separate numerical repeat. The score code never uses this estimate.
        sample=np.arange(50*j+3,len(h),200)
        p=bank(step,8192),fold[sample]
        more=evaluate(h[sample],r[sample],m,gap,N=8192,limit=40.,prior=p)
        base=abs(more['base']-vals['base'][sample]).max()
        slope=max(abs(vals[k][sample]-more[k]).max()for k in KEYS)
        if base>1.e-5 or slope>.05:raise ArithmeticError((tag,m,j,base,slope))
        batch.append(vals)
        line=dict(tag=tag,m=m,j=j,h=gap,n=len(h),omitted=miss,repeat=len(sample),
                  baseline=base,tangent=slope,seconds=time.perf_counter()-start)
        print(tag,m,j,round(line['seconds'],1),flush=True);rows.append(line)
    v={k:np.stack([p[k]for p in batch],axis=1)for k in KEYS}
    v.update(obs_id=d['note'],obs_sensor=d['sensor'],fold=fold,grid=rate.GRIDS[tag])
    archive(filename(tag,m),v)
    write(f'prior_data_{tag}{m}',rows)
def get(tag,m):
    d,fold=active_rows(tag,m)
    b=load(filename(tag,m))
    assert np.array_equal(d['note'],b.pop('obs_id'))and np.array_equal(d['sensor'],b.pop('obs_sensor'))
    assert np.array_equal(b.pop('fold'),fold)and np.array_equal(rate.GRIDS[tag],b.pop('grid'))
    return b
def jobs(worker=0,total=1):
    tasks=[(k,m)for k in ('d10','d30','d05','d15','d25','rotor','d20','tail','far')for m in (2,3,4)]
    for tag,m in tasks[worker::total]:
        if filename(tag,m).exists():continue
        prep(tag,m)
if __name__=='__main__':jobs(*map(int,sys.argv[1:]))
