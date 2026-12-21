"""Fixed development grid for finite-covariance even pairs and rank controls."""
from common import np, time, save
from gramaudit_aug import law, panel, corrected, solve
from gramaudit_dev import CASES

SEED=3182000000
METHODS=('single','single_rank','single_nonlinear','even','even_rank','even_nonlinear')
DESIGN=CASES+((3,12,.0003),(3,48,.0003),(3,192,.0003),(3,512,.0003))


def run():
    rows=[]
    start=time.perf_counter()
    for i,(m,K,la) in enumerate(DESIGN):
        n=4096 if K<=48 else (3072 if K<=192 else 1536)
        seed=SEED+30000*i
        raw=panel(m,K,la,n,seed,True)
        M,B=law(K,m,la)
        w=np.linalg.solve(M,B)
        U=np.linalg.inv(M)
        results=[]
        for method in METHODS:
            A,H=corrected(raw,method)
            cost=2 if method.startswith('even') else 1
            z=H-A@w
            z-=z.mean(0)
            v=np.sum(z*(z@U),axis=1)*cost
            K0=A.mean(0)
            B0=H.mean(0)
            plug=np.linalg.solve(K0,B0)
            stats=dict(dispersion=v.mean(),p99=np.quantile(v,.99),peak=v.max(),
                       rel_se=v.std(ddof=1)/np.sqrt(n)/v.mean(),toe=(plug-w)@M@(plug-w),
                       eig=np.linalg.eigvalsh(K0)[0],
                       gram=cost*np.mean(np.sum((A-K0)**2,axis=(1,2))),
                       rhs=cost*np.mean(np.sum((H-B0)**2,axis=1)))
            for adaptive in (False,True):
                name=method+('_adaptive' if adaptive else '')
                estimates=[]
                hit=0
                count=256
                for j in range(0,n,count):
                    d={key:x[j:j+count] for key,x in raw.items()}
                    fit,status,val=solve(d,name,M,count)
                    estimates.append(fit)
                    hit+=status
                u=np.stack(estimates)
                err=u-u.mean(0)
                vv=(err@M*err).sum(1)
                results.append(dict(i=i,m=m,K=K,la=la,n=n,seed=seed,cost=cost,method=name,
                    sample=count,repeats=len(estimates),variance=vv.sum()/(len(estimates)-1),
                    max_var=vv.max(),hit=hit,**stats))
        rows.extend(results)
        ratios=[r['dispersion']/results[0]['dispersion'] for r in results[::2]]
        print(i,m,K,la,np.round(ratios,5).tolist(),round(time.perf_counter()-start,2),flush=True)
        save('gramaudit_aug_dev',rows)
    return rows


if __name__=='__main__':
    run()
