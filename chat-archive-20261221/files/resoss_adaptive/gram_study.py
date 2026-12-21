"""Two independent estimator fits, paired hard testing and risk-variance separation."""
from gram_fit import *
from gram_dev import CASES,study
from readrisk_data import pool
from period_core import draws
from period_store import dump,load
from functools import lru_cache

REPS=32
LEVELS=(128,512,1024)
TOTAL=1024
MAIN='adaptive'
REFERENCES=('raw','rb','teacher','weak','process','poisson','T','ant','unit','analytic')
ADDITIONAL=('ant2','gradient','only_design','unscaled','frozen','fixed','zero','raw_prior')
OPTS={k:dict(rule=k)for k in (*REFERENCES,*ADDITIONAL)if k not in ('zero','raw_prior')}
OPTS.update(adaptive=dict(ridge=.002,prior=1.,cap=1.),plus=dict(boost=True,ridge=.01,prior=.5))
MODEL_NAMES=list(OPTS)+['zero','raw_prior']
def seed(i,u):return 3100000000+1000000*i+20000*u
def path(i,u):return ROOT/'gram_trials'/f'stats_{i:02d}_{u:02d}.npz'

def generate(K,m,la,s,n):
    size=2**int(np.log2(min(n,256,16384//K)))
    assert n%size==0
    chunks=[]
    for j in range(n//size):
        key=s+j
        d=study(size,K,m,la,key)
        # Only recreate common random numbers. The timed implementations do
        # not have to regenerate Gaussian variables for their own control.
        A,X,W,R=correction(draws(size,K,m,key),m,la,d['t'])
        d.update(a=A,b=X,c=W,d=R)
        chunks.append(d)
    out={k:np.concatenate([x[k]for x in chunks])for k in chunks[0]}
    if not all(np.isfinite(x).all()for x in out.values()):raise ArithmeticError('simulation blew up')
    return out
def solve_all(data,K,m,la,p,n):
    M,B=law(K,m,la)
    a=experiment(data,(M,B),p,n,OPTS)
    P,b=prior(K,m,la)
    c=np.linalg.solve(P[:p,:p],b[:p])
    a['raw_prior']=(c,0,0.,None,None,np.zeros((2,4)))
    a['zero']=(np.zeros(p),0,0.,None,None,np.zeros((2,4)))
    assert set(a)==set(MODEL_NAMES)
    return np.stack([a[k][0]for k in MODEL_NAMES]),np.array([[a[k][1],a[k][2]]for k in MODEL_NAMES]),a[MAIN][5]
def evaluation(v,p,K,m,la):
    X=v['x'][:,:p]
    Sz=(v['A'][:,:p,:p]+v['AZ'][:,:p,:p])*.5
    S=Sz.mean(0);B=v['ant'][:,:p].mean(0)
    A=v['A'][:,:p,:p];T=v['T'][:,:p]
    mat=law(K,m,la)[0][:p,:p]
    w,h,z,D,G,co=fit_cv(A,T,v['a'][:,:p,:p],v['b'][:,:p,:p],v['c'][:,:p],v['d'][:,:p],mat,cap=1.)
    M=np.stack([S,A.mean(0),D])
    q=np.stack([B,T.mean(0),G])
    # Test-only diagnostics. The first channel uses the original t and -t.
    assert len(v['t'])==TOTAL and np.max(abs(A-X[:,:,None]*X[:,None,:]))<1.e-6
    return M,q
@lru_cache(None)
def accuracy(K,m,la):
    a,b=law(K,m,la)
    c,d=law(K,m,la,38)
    return max(abs(a-c).max()/abs(c).max(),abs(b-d).max()/abs(d).max())
def output(i,u,v):
    K,m,la=CASES[i]
    s=seed(i,u)
    if accuracy(K,m,la)>2.e-8:raise ArithmeticError
    runs=dict(i=i,u=u,K=K,m=m,la=la,s=s,names=np.array(MODEL_NAMES),quad=accuracy(K,m,la))
    a,b,z=[subset(v,slice(k*TOTAL,(k+1)*TOTAL))for k in range(3)]
    for p in (1,5):
        M,B=evaluation(z,p,K,m,la)
        runs[f'm{p}']=M;runs[f'b{p}']=B
        for n in LEVELS:
            w=[];info=[];coeff=[]
            for x in (a,b):
                q,ds,g=solve_all(x,K,m,la,p,n)
                w.append(q);info.append(ds);coeff.append(g)
            h=f'{p}_{n}'
            runs['w'+h]=np.stack(w)
            runs['debug'+h]=np.stack(info)
            runs['weight'+h]=np.stack(coeff)
    if not all(np.isfinite(q).all()for k,q in runs.items()if k!='names'):raise ArithmeticError((i,u))
    return runs
def run(worker=0,total=1):
    cases=[(i,u)for u in range(REPS)for i in range(len(CASES))]
    for j,(i,u)in enumerate(cases):
        if (j+u)%total!=worker or path(i,u).exists():continue
        start=time.perf_counter()
        K,m,la=CASES[i]
        data=generate(K,m,la,seed(i,u),TOTAL*3)
        result=output(i,u,data)
        dump(path(i,u),result)
        print(j,i,u,round(time.perf_counter()-start,2),flush=True)

def check():
    from gram_finite import main_data
    rows=[]
    for i in (0,3,10,13,15,20):
        K,m,la=CASES[i]
        s=3070000000+i*20000
        data=generate(K,m,la,s,3*TOTAL)
        result=output(i,0,data)
        merr=0.
        for k in (1,5):
            w=result[f'w{k}_{TOTAL}'][0]
            X=data['x'][:TOTAL,:k]
            ve=3*TOTAL
            ah=np.linalg.lstsq(X,data['t'][:TOTAL]*np.sqrt(K)/la,rcond=None)[0]
            if result[f'debug{k}_{TOTAL}'][0,0,0]==0:
                merr=max(merr,abs(ah-w[0]).max())
            # Direct test loss difference from true paired t versus moments.
            d=draws(16,K,m,s)
            u=data['x'][2*TOTAL:,:k]
            # Recover Y(-theta) features through the signed cross moment.
            a=data['ant'][2*TOTAL:,:k]
            t=data['t'][2*TOTAL:]*np.sqrt(K)/la
            v=u-2.*a/t[:,None]
            M=result[f'm{k}'][0];B=result[f'b{k}'][0]
            for key in (MAIN,'analytic','T','poisson'):
                c=w[MODEL_NAMES.index(key)]
                val=.5*np.mean((u@c)**2+(v@c)**2-2.*t*((u-v)@c))
                merr=max(merr,abs(val-c@(M@c-2.*B)))
        print(i,merr,result['quad'],flush=True)
        assert merr<1.e-7
        rows.append(dict(i=i,K=K,m=m,la=la,err=merr,quad=result['quad']))
    save('gram_study_check',rows)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    elif sys.argv[1]=='run':run(*map(int,sys.argv[2:]))
    else:raise KeyError
