"""End-to-end and solution-only benchmarks. The reference compiled kernel has its own environment."""
from space_fit import *
import gc
def run():
    torch.set_num_threads(1)
    banks={k:load_bank(destination(0,k)) for k in ('neural','stencil','local','dynamic')}
    t=[]
    for n in (1,256):
        eps=.06;lam=.5
        y=physical_series(1050000000+n*100, n,12,eps,lam)
        x=fast_x(y,eps)
        def solve(z,key):
            if key.startswith('rank'):
                out=path(z,pre='rank',steps=int(key[4:])-1)
            elif key.startswith('gal'):
                return rs.galerkin(z,steps=int(key[3:])-1,pre='block')[int(key[3:])-1]
            else:out=path(z,banks[key])
            for w in out:pass
            return w
        def total(key):
            q=fast_x(y,eps)
            w=solve(q,key)
            return score(assemble(*product(q,w),q['log']),lam)
        def full():return score(oracle(y,eps),lam)
        actions=dict(construct=lambda:fast_x(y,eps),full=full)
        for key in ['rank3','rank5','gal3','gal5',*banks]:
            actions[key+'_solve']=lambda k=key:solve(x,k)
            actions[key+'_total']=lambda k=key:total(k)
        rng=np.random.default_rng(1050001000+n*100)
        gc.collect()
        for r in range(-2,15):
            for k in rng.permutation(list(actions)):
                start=time.perf_counter_ns()
                y0=actions[k]()
                us=(time.perf_counter_ns()-start)*.001/n
                if k!='construct':assert np.isfinite(y0).all()
                if r>=0:t.append(dict(n=n,key=k,rep=r,microseconds=us))
        print(n,{k:round(float(np.median([a['microseconds']for a in t if a['n']==n and a['key']==k])),2)
                  for k in actions},flush=True)
    save('space_times',t)
if __name__=='__main__':run()
