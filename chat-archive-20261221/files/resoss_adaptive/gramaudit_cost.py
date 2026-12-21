"""Single-thread, fixed *physical* work and method-specific time profile.

Two sources of time reduction are intentionally allowed for pairs: only half
the raw draws are generated, and the Gaussian projection is sign-equivariant.
Checks verify the outputs against the more expensive validation implementation.
"""
from common import np, save, time, sys, table
from period_core import draws
from readrisk_core import feature, context, response
from gram_engine import simulate_one
from gram_fit import fit_cv
from gram_sensor import gaussian, correction, constants, static, law, AMP, D0
from gramaudit_anti import full_moments, mirrored, clipped, Static, outer
from gramaudit_aug import pooled_scale, nonlinear_rank, panel, solve

SEED=3189000000
METHODS=('single_adaptive','single_nonlinear_adaptive','even_nonlinear_adaptive')
CASES=((3,12,.1),(1,48,1.),(3,192,.1),(1,768,.1),(3,768,1.))


def pair_controls(d,m,la,t):
    z,u,w,f,rad,tang,off,xi=gaussian(d,m,la)
    K=w.shape[1]
    M,B=law(K,m,la)
    E,k,U=static(d,m,la)
    A=outer(E)*U[:,None,None]-M
    W=AMP/3.*E*k[:,None]-B
    s=clipped(.25*np.mean(abs(np.diff(xi,axis=1))**2,axis=1))
    h=xi.mean(1)
    q=.5*(1.-t*t)
    XX=0.
    RR=0.
    for sign in (1.,-1.):
        x=z+sign*h
        x=x/np.maximum(1.,abs(x)/1.6)
        F=context(x,s)
        R=response(x,m)/s
        g=(f.conj()*R).real.sum(1)
        I=constants(K)[0]*(response(z,m).conj()*R).real.sum(1)
        c=R*u.conj()
        V=(rad*c.real**2+tang*c.imag**2).sum(1)+2.*off*c.imag.prod(1)
        XX=XX+.5*outer(F)*(g*g-V)[:,None,None]
        RR=RR+.5*AMP*(q-1./3.)[:,None]*F*I[:,None]
    return A,XX,W,RR


def physical(d,m,K,la,t):
    y,dy=simulate_one(d,m,t,la/K,True,False)[:2]
    return full_moments(*feature(y,m,dy),K,la,t)


def block(name,m,K,la,key,n,source_n):
    # The locked validation panel takes the first half of a full raw draw.
    # Reproduce the final partial block's raw stream before slicing it. No
    # unneeded trajectories are simulated. Changing the RNG batch shape
    # changes all subsequent coordinates, even when the seed is fixed.
    d=tuple(x[:n] for x in draws(source_n,K,m,key))
    t=np.random.default_rng(key+1).uniform(-1.,1.,n)
    S,T=physical(d,m,K,la,t)
    if name.startswith('even'):
        N,H=physical(mirrored(d),m,K,la,t)
        S=.5*(S+N)
        T=.5*(T+H)
        A,X,W,R=pair_controls(d,m,la,t)
    else:
        A,X,W,R=correction(d,m,la,t)
    if 'nonlinear' in name:
        model=Static(d,m,la)
        q=la*(2.*D0+(d[5]*abs(model.x))**2)/(6.*K**2)
        a,b=nonlinear_rank(model,d[6],q,pooled_scale(d))
        A+=a
        W+=b
    return S,T,A,X,W,R


def readout(name,m,K,la,key,n):
    law.cache_clear()
    start=time.perf_counter()
    M,B=law(K,m,la)
    pre=time.perf_counter()
    size=min(128,max(1,8192//K))
    count=n//2 if name.startswith('even') else n
    moments=[block(name,m,K,la,key+3*j,min(size,count-i),min(size,n-i))
             for j,i in enumerate(range(0,count,size))]
    x=tuple(np.concatenate(q)for q in zip(*moments))
    fit=time.perf_counter()
    v=fit_cv(*x,M,ridge=.002,prior=1.,cap=1.)[0]
    stop=time.perf_counter()
    return v,dict(total=stop-start,pre=pre-start,simulate=fit-pre,fit=stop-fit)


def check():
    rows=[]
    for i,(m,K,la)in enumerate(CASES):
        k=3189500000+i*5000
        n=96
        d=panel(m,K,la,n,k,True)
        M=law(K,m,la)[0]
        for method in METHODS:
            u=solve(d,method,M,n)[0]
            v,tm=readout(method,m,K,la,k,n)
            err=np.linalg.norm(u-v)/(1.e-15+np.linalg.norm(u))
            assert err<1.e-8,(m,K,la,method,err)
            rows.append(dict(m=m,K=K,la=la,n=n,method=method,seed=k,relative=err))
    save('gramaudit_cost_check',rows)
    print('maximum coefficient error',max(row['relative'] for row in rows),flush=True)


def benchmark(repeats=7,n=1024):
    check()
    rng=np.random.default_rng(3189560000)
    allrows=[]
    summary=[]
    for i,(m,K,la)in enumerate(CASES):
        for u in range(repeats):
            key=SEED+80000*i+5000*u
            assert key+1000<3189500000
            for j,method in enumerate(rng.permutation(METHODS)):
                v,t=readout(str(method),m,K,la,key,n)
                assert np.isfinite(v).all()
                allrows.append(dict(i=i,u=u,m=m,K=K,la=la,n=n,method=method,
                                    seed=key,position=j,**t))
        save('gramaudit_cost_raw',allrows)
        def field(name,f):
            return np.array([r[f]for r in allrows if r['i']==i and r['method']==name])
        baseline=field(METHODS[0],'total')
        for method in METHODS:
            x=field(method,'total')
            row=dict(i=i,m=m,K=K,la=la,n=n,method=method,repeats=repeats,low=x.min(),high=x.max(),
                     relative=np.median(x/baseline),**{k:np.median(field(method,k))for k in t})
            summary.append(row)
            print(i,method,'ms',round(1.e3*row['total'],2),'relative',round(row['relative'],3),flush=True)
        save('gramaudit_cost_summary',summary)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='check':check()
    else:benchmark()
