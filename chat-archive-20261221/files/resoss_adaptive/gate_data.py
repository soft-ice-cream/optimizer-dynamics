"""Data and paired checks for the expert selector. No optimizer imports."""
from gate_experts import *
GROUPS='IJKLMNO'
def pilotseed(k,r=0):
    return 3973000000+400000*GROUPS.index(k)+50000*r
def devpath(k,r=0):
    return ROOT/'gate_dev_cache'/f'{k}_{r}.npz'
def roll(k,s,train_n=8192,test_n=1024,check=16):
    d=SPEC[k];t0=time.perf_counter()
    a=sample(d,train_n,s);t1=time.perf_counter()
    q=holdout(d,s,test_n);Y=q['end'][:,0]
    # Full prior grid, no pruning.
    size=max(320,128*int(np.ceil(d.m*d.nu/d.heat))) if d.nu else 1
    h=held(q['z'],q['t'],d,Y,size=size,cut=0.)
    elapsed=time.perf_counter()-t1
    h.update(Y=Y,peak=q['peak'][:,0])
    if check:
        w=np.unique(np.r_[np.arange(min(test_n,check)),h['peak'].argmax(),h['local'][:,0].argmin(),
                    h['local'][:,1].argmin(),abs(h['local'][:,0]-h['local'][:,1]).argmax()])
        u=held(q['z'][w],q['t'][w],d,Y[w],batch=6,size=2*size,cut=0.,rad=11.)
        dif=np.stack([abs(guarded(u[j],Y[w])-guarded(h[j][w],Y[w]))for j in TENSORS])
        h.update(idx=w,check=dif)
    return dict(s=s,k=k,a=a,b=h,train_cpu=t1-t0,test_cpu=elapsed)
def dev(k,r=0,n=1536):
    p=devpath(k,r)
    if p.exists():return
    s=pilotseed(k,r)
    h=roll(k,s,8192,n)
    dump(p,h);b=h['b']
    v=guarded(b['local'],b['Y'])
    print(k,r,round(h['train_cpu'],2),round(h['test_cpu'],2),round(b['check'].max(),5),
         *np.round(1000.*(v-v[:,:1]).mean(0),2),flush=True)
def run(worker,total,reps=1):
    for j,(k,r)in enumerate((k,r)for r in range(reps)for k in GROUPS):
        if j%total==worker:dev(k,r)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
