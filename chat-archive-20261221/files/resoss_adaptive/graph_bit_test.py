"""Separate NumPy/Numba inference reference. Record hashes of every binary test batch."""
from graph_plan import *
import bitref
def run():
    for i in range(REPEATS):
        for j,(n,lam) in enumerate(SETTINGS):
            f=ref_file(i,j)
            if f.exists():continue
            y,t=test_set(i,j)
            u=observe(y,'bit').reshape(-1,T,P)
            start=time.perf_counter()
            m,r,Q=bitref.estimate_gram(u,EPS0)
            mid=time.perf_counter()
            s,H=graph_system(factors(m,n),factors(r,n),factors(Q,n))
            z=solve(s,H,lam)
            assert z.shape==t.shape and np.isfinite(z).all()
            save_to(f,dict(code=sign_hash(y),labels=t.astype('uint8'),logit=z.astype('float32'),
                           fit=mid-start,seconds=time.perf_counter()-start))
            print(i,j,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':run()
