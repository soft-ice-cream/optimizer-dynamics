"""Rebuild every principal target from the one-filter implementation.
The cached models and original supervision are never overwritten here.
"""
from crossdyn_plan import *
from crossdyn_analytic import target
def reconstruct(law,u):
    from crossdyn_fast import fast
    tr=select(load(path(CACHE,law,u))['train'],N)
    s=seed(law,u)
    stuff=[]
    for j in range(0,N,256):
        d=draws(256,s+j//256)
        z=np.random.default_rng(s+1000+j//256).normal(size=256)
        t,jac=coupling(z,AMP)
        y,ell,peak,a=fast(d,t,law)
        a.update(joint=ell*jac,obs=y,features=working(y,law),
                 conditioning=working(y,law,teacher=tuple(d[k] for k in (0,1,2,3,5,6))))
        stuff.append(a)
    d={k:np.concatenate([v[k] for v in stuff]) for k in stuff[0]}
    rows=dict(law=law,u=u,**{k:np.max(abs(d[k]-tr[k])) for k in d})
    old=target(tr,'joint/int')
    new=target({**tr,**d},'joint/int')
    rows.update(err_target=np.max(abs(new-old)),float32_changed=np.count_nonzero(new.astype(np.float32)!=old.astype(np.float32)))
    if max(rows[k]for k in d)>1.e-8 or rows['err_target']>1.e-9:
        raise ArithmeticError('Deployment label mismatch')
    return rows

def run():
    rows=[reconstruct(law,u) for law,u in cases(False)]
    save('crossdyn_fast_audit',rows)
    print({k:max(x[k]for x in rows) for k in rows[0] if k not in ('law','u')})
    print('different float32 target entries',sum(x['float32_changed']for x in rows))
if __name__=='__main__':run()
