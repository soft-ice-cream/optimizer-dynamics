"""Secondary tuning study. Validation conditions do not occur in the 160 tests."""
from phaseform import *
def vfile(k,r):return ROOT/'phasepilot_cache'/f'val_{k}_{r}.npz'
def mfile(k,r,n):return ROOT/'phasepilot_cache'/f'net_{k}_{r}_{n}.npz'
def valseed(k,r):return 3890000000+list(DESIGNS).index(k)*1000000+50000*r
def generate_validation(k,r,n=2048):
    d=DESIGNS[k]
    s=valseed(k,r)
    out=vfile(k,r)
    if out.exists():return
    b=holdout(d,s,n)
    Y=b['end'][:,0]
    p=query(b['z'],b['t'],Y,d,128,max(640,128*int(np.ceil(d.m*d.nu/d.heat))) if d.nu>.05 else 95,8.,batch=128)
    x=dict(seed=s,feature=b['feature'],end=Y,**light(p))
    dump(out,x)
def run():
    tic=time.perf_counter()
    for r in range(6):
        for k in 'ABCDGH':
            generate_validation(k,r)
            print(k,r,round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':run()
