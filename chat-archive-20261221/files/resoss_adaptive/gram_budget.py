"""Warm single-thread timings with independent executables for each estimator."""
from common import *
from gram_engine import sample,simulate_one,AMP
from gram_fit import *
from rbtheta import posterior
from gram_dev import CASES

METHODS=('raw','rb','ant','T','unit','adaptive','analytic')
TIMED=(1,5,11,13,17,21)
def moment(key,K,m,la,n,seed):
    b=la/np.sqrt(K);tau=la/K
    use=key in ('unit','adaptive')
    derivative=key=='T'or use
    d,t=sample(n,K,m,seed)
    y,dy,heat=simulate_one(d,m,t,tau,derivative,key=='rb')
    if derivative:
        x,path=feature(y,m,dy)
        T=AMP*.5/b*(1.-t*t)[:,None]*path
    else:
        x=feature(y,m)
        v=t
        if key=='rb':
            u,w=posterior(np.column_stack([heat[:,0]+AMP*t*heat[:,1],-heat[:,1]]),AMP,32)
            v=(w*u).sum(1)
        T=x*(v/b)[:,None]
    outer=lambda x:x[:,:,None]*x[:,None,:]
    a=outer(x)
    if key=='ant':
        z=feature(simulate_one(d,m,-t,tau,False,False)[0],m)
        a=.5*(a+outer(z))
        T=(.5*t/b)[:,None]*(x-z)
    return (a,T,*correction(d,m,la,t))if use else (a,T)

def obtain(key,K,m,la,seed,n=1024,clear=True):
    if clear:law.cache_clear()
    start=time.perf_counter()
    M,B=law(K,m,la)
    prior_time=time.perf_counter()-start
    blocks=0.
    if key=='analytic':
        c=solve(M,B,M)[0]
    else:
        length=n//2 if key=='ant' else n
        size=2**int(np.log2(min(length,256,16384//K)))
        assert length%size==0
        t0=time.perf_counter()
        pool=[moment(key,K,m,la,size,seed+j)for j in range(length//size)]
        v=[np.concatenate(a)for a in zip(*pool)]
        blocks=time.perf_counter()-t0
        if key in ('unit','adaptive'):
            if key=='adaptive':c=fit_cv(*v,M,cap=1.)[0]
            else:c=solve(*correct(*v,slice(None),np.ones(4)),M)[0]
        else:c=solve(v[0].mean(0),v[1].mean(0),M)[0]
    total=time.perf_counter()-start
    return c,dict(total=total,prior=prior_time,pool=blocks,after=total-prior_time)
def check():
    import gram_study as ref
    rows=[]
    for i in TIMED:
        K,m,la=CASES[i]
        r=ref.load(ref.path(i,0))
        for j,k in enumerate(METHODS):
            v,ds=obtain(k,K,m,la,ref.seed(i,0))
            base=r['w5_1024'][0,ref.MODEL_NAMES.index(k)]
            err=np.max(abs(v-base))/max(np.max(abs(base)),1.e-12)
            assert err<2.e-8,(i,k,err)
            rows.append(dict(i=i,K=K,m=m,la=la,key=k,err=err))
        print(i,max(x['err']for x in rows),flush=True)
    save('gram_budget_check',rows)
def budget(reps=7):
    rows=[]
    rng=np.random.default_rng(3200900000)
    for k in METHODS:obtain(k,12,3,1.,3200999999,128)
    for i in TIMED:
        K,m,la=CASES[i]
        for u in range(reps):
            seed=3201000000+i*200000+u*12000
            for k in rng.permutation(METHODS):
                w,t=obtain(k,K,m,la,seed)
                if not np.isfinite(w).all():raise ArithmeticError
                rows.append(dict(i=i,K=K,m=m,la=la,u=u,key=k,seed=seed,**t))
            print(i,u,flush=True)
        save('gram_budget',rows)
    report()
def report():
    s=table('gram_budget')
    r=[]
    for i in TIMED:
        K,m,la=CASES[i]
        for key in METHODS:
            z=[v for v in s if int(v['i'])==i and v['key']==key]
            q=lambda f:np.array([float(v[f])for v in z])
            c=q('total')
            r.append(dict(i=i,K=K,m=m,la=la,key=key,n=len(c),low=c.min(),high=c.max(),
               **{k:np.median(q(k))for k in ('total','prior','pool','after')}))
        print(i,*[k+' %.4f'%next(x['total']for x in r if x['key']==k and x['i']==i)for k in METHODS])
    save('gram_budget_summary',r)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    elif sys.argv[1]=='budget':budget(*map(int,sys.argv[2:]))
    elif sys.argv[1]=='report':report()
    else:raise KeyError
