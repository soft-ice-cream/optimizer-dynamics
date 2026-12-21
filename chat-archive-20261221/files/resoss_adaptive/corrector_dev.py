from corrector import *
def sufficient(z,ms,alpha=.85):
    K=system(design(z['x'],ms),z['y'])
    b=zscore(z,ms)
    c=zscore(z,ms,alpha) if 'v' in z else b
    return K,b,c,loss(z['base'],z['y']).mean(0)
def calc(w,S,c=False):
    K,b,d,r=S
    q=(w.conj()*(K@w[...,None]).squeeze(-1)).real.sum(1)
    v=(w.conj()*(d if c else b)).real.sum(1)
    return v,q,r
def solve(S,penalty,cv=False):
    K,b,d,r=S
    return np.linalg.solve(K+penalty*np.eye(K.shape[-1]),(d if cv else b)[...,None]).squeeze(-1)
def split(z,n,ratio=.75):
    return take(z,slice(0,int(ratio*n))),take(z,slice(int(ratio*n),n))
def compare():
    n0=8192
    ms=ann.center(dataset(4096,31100000,'std','band')['x'])
    np.savez(ROOT/'frozen_features.npz',mean=ms[0],sd=ms[1])
    tests=[dataset(8192,30200000+j*20000,tag,'test') for j,tag in enumerate(('std','stress'))]
    sizes=[256,1024,4096,8192]
    test=[sufficient(d,ms) for d in tests]
    log=[];t=time.perf_counter()
    for rep in range(6):
        z=dataset(n0,31200000+rep*10000,'std','band')
        for n in sizes:
            a,b=split(z,n)
            fit_stat=sufficient(a,ms)
            cal_stat=sufficient(b,ms)
            full=sufficient(take(z,slice(0,n)),ms)
            for p in (.005,.03,.15,.6,2.,8.,32.):
                for cv in (0,1):
                    w=solve(fit_stat,p,cv)
                    d,v,base=calc(w,cal_stat,cv)
                    lam=float(np.clip(d.mean()/max(1.e-12,v.mean()),0.,1.))
                    w0=solve(full,p,cv)
                    for kind,u in [('shrink',lam*w),('fixed',w0)]:
                        for j,s in enumerate(test):
                            d,v,r=calc(u,s)
                            log.append(dict(rep=rep,n=n,case=['std','stress'][j],cv=cv,ridge=p,kind=kind,lam=lam if kind=='shrink' else 1.,
                                 baseline=r.mean(),mse=(r-2*d+v).mean(),gain=(2*d-v).mean(),signal=d.mean(),size=v.mean()))
        print(rep,round(time.perf_counter()-t,2),flush=True)
        save('corrector_dev',log)
    report()
def report():
    rows=table('corrector_dev')
    for n in (256,1024,4096,8192):
        for cv in [0,1]:
            for k in ['shrink','fixed']:
                inds=[r for r in rows if int(r['cv'])==cv and int(r['n'])==n and r['kind']==k]
                vals=[]
                for p in sorted(set(float(r['ridge']) for r in inds)):
                    a,b=[np.mean([float(r['gain']) for r in inds if float(r['ridge'])==p and r['case']==tag]) for tag in ('std','stress')]
                    vals.append((a,b,p))
                a,b,p=max(vals)
                print(n,cv,k,'dev best',p,round(1e6*a),round(1e6*b))
if __name__=='__main__':compare()
