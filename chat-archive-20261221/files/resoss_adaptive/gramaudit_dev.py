"""Paired development diagnostics, separate from the main Gram experiments."""
from common import np, save, time, sys
from period_core import draws
from readrisk_core import actual, feature
from gram_control import coefs
from gram_sensor import correction
from gramaudit_anti import mirrored, corrected, controls, solve
from gramaudit_moments import exact_prior, AMP

SEED=3181000000
CASES=((3,12,.1),(3,48,.1),(3,192,.1),(3,768,.1),
       (3,12,1.),(3,48,1.),(3,192,1.),(3,768,1.),
       (1,12,.1),(1,48,.1),(1,192,.1),(1,768,.1),
       (1,12,1.),(1,48,1.),(1,192,1.),(1,768,1.),
       (2,48,1.),(3,12,8.64),(3,48,8.64),(1,48,8.64))
COST={'anti_raw':2,'anti_base':2,'anti_interior':2,'anti_all':2,'anti_orthogonal':2,'anti_sensor':2}


def sample(d,m,la,t):
    K=d[7].shape[1]
    points=[]
    for data in (d,mirrored(d)):
        y,dy,L,h=actual(data,m,AMP*t,la/K)
        points.append(feature(y,m,dy))
    vals=corrected(d,m,la,t,*points,stages=True)
    A,B,U,V=coefs(d,m,la,t,*points[0])
    assert np.max(abs(A-vals['path'][0]))<1.e-9
    assert np.max(abs(B-vals['path'][1]))<1.e-9
    for key in ('leading','orthogonal'):
        vals[key]=(A-U['static']-U[key],B-V['static']-V[key])
    M,N,W,R=correction(d,m,la,t)
    vals['sensor']=(A-M-N,B-W-R)
    for k in ('orthogonal','sensor'):
        vals['anti_'+k]=tuple(q+(a-b) for q,a,b in zip(vals[k],vals['anti_raw'],vals['path']))
    return vals


def panel(m,K,la,n,seed):
    raw={}
    size=min(128,8192//K)
    for j,i in enumerate(range(0,n,size)):
        key=seed+3*j
        d=draws(min(size,n-i),K,m,key)
        t=np.random.default_rng(key+1).uniform(-1.,1.,len(d[0]))
        z=sample(d,m,la,t)
        for a,vals in z.items():
            raw.setdefault(a,[]).append(vals)
    return {k:tuple(np.concatenate(w) for w in zip(*a)) for k,a in raw.items()}


def dev():
    rows=[]
    start=time.perf_counter()
    for i,(m,K,la) in enumerate(CASES):
        n=4096 if K<=48 else (3072 if K<=192 else 1536)
        seed=SEED+50000*i
        raw=panel(m,K,la,n,seed)
        M,B=exact_prior(K,m,la)
        U=np.linalg.inv(M)
        w=U@B
        ref=raw['anti_all']
        s=ref[0].mean(0)
        b=ref[1].mean(0)
        fitted=np.linalg.solve(s,b)
        stats={}
        for k,(A,T) in raw.items():
            A0=A-A.mean(0)
            T0=T-T.mean(0)
            z=T0-A0@w
            z2=T0-A0@fitted
            cost=COST.get(k,1)
            v=np.sum((z@U)*z,axis=1)*cost
            v2=np.sum((z2@U)*z2,axis=1)*cost
            diag=np.linalg.eigvalsh(A.mean(0))[0]
            row=dict(i=i,m=m,K=K,la=la,n=n,seed=seed,method=k,cost=cost,
                dispersion=v.mean(),plug=v2.mean(),p99=np.quantile(v,.99),max=np.max(v),
                relative_se=v.std(ddof=1)/np.sqrt(n)/v.mean(),min_eig=diag,
                gram=np.mean(np.sum(A0**2,axis=(1,2)))*cost,term=np.mean(np.sum(T0**2,axis=1))*cost,
                model=(fitted-w)@M@(fitted-w))
            rows.append(row)
            stats[k]=v.mean()
        out={k:round(stats[k]/stats['orthogonal'],5)for k in ('sensor','anti_orthogonal',
                                        'anti_sensor','one','anti_base','anti_interior','anti_all')}
        print(i,m,K,la,out,round(time.perf_counter()-start,2),flush=True)
        save('gramaudit_dev',rows)
    return rows


if __name__=='__main__':
    dev()
