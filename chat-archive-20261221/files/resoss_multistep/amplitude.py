"""Post-hoc check of a Taylor coefficient at two amplitudes using identical signed probes."""
from response import *
def evaluate(r,m,k):
    def ten(x):return torch.as_tensor(x,device=device,dtype=torch.float32)
    with np.load(OUT/'digits.npz')as d:x,y=[ten(d[a])for a in ('x','y')]
    with np.load(OUT/f's_{r}_{m}_{k}.npz')as d:
        o,v,u=[ten(a)for a in (d['t'],d['v'],d['U'][:,0].copy())]
        beta,eta=float(d['beta']),float(d['eta'])
        idx=torch.as_tensor(np.random.default_rng(int(d['seed'])).integers(len(x),size=(32,128,32)),device=device)
    outs=[]
    amps=ten([.10,-.10,.50,-.50]).repeat_interleave(128).view(-1,1)
    for base in [v,v-u*(u@v)]:
        vel=base.repeat(512,1)
        t=o.repeat(512,1)
        for j in range(32):
            full=grad(t,x[None],y[None])
            ids=idx[j].repeat(4,1)
            batch=grad(t,x[ids],y[ids])
            vel=beta*vel-eta*(full+amps*(batch-full))
            t=t+vel
        val=loss(t,x[None],y[None])
        outs.append(val.reshape(2,2,128))
    a=torch.stack(outs).cpu().numpy()
    assert np.isfinite(a).all()
    np.savez(OUT/f'alpha_{r}_{m}_{k}.npz',end=a)
if __name__=='__main__':
    tic=time.perf_counter()
    for r in range(4):
        for m in range(3):
            for k in (50,250,750):evaluate(r,m,k)
        print(r,time.perf_counter()-tic,flush=True)
