"""CPU sensitivity to Python function calls and vectorized batch size. No random paths."""
from cost_reliability import *
from audit_control.deterministic import trajectory
from statistics import median
def main():
    with np.load(WORK/'hidden_train.npz') as f:
        data={k:f[k][OFFSET:OFFSET+N] for k in f.files if k!='clean'}
        z=f['clean'][OFFSET:OFFSET+N,H-1].astype(complex)
    results=[]
    for n in (1,32,3072,8192):
        idx=np.arange(n)%len(z)
        z0=z[idx]
        p={k:v[idx] for k,v in data.items()}
        loops=40 if n<1000 else 12
        order=['identity','step','raw3','raw4','raw8']
        def call(k):
            if k=='identity':return z0
            if k=='step':return step(p,z0,EPS)
            return trajectory(p,z0,eps=EPS,steps=int(k[-1]),grid=(1,))[:,0]
        times={k:[] for k in order}
        for i in range(6):
            for k in np.random.default_rng(i+875331).permutation(order).tolist():
                t=time.perf_counter()
                for j in range(loops):call(k)
                elapsed=(time.perf_counter()-t)/loops
                if i:times[k].append(elapsed)
        us={k:median(v)*1.e6 for k,v in times.items()}
        print(n,us)
        results.append(dict(n=n,batch_us=us,per_input_us={k:v/n for k,v in us.items()},samples_s=times))
    (HERE/'cost_dispatch.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
