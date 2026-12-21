"""Alternate backward quadratic recursion, numerical cross-checks and raw-data policy audit."""
from predict import *
import csv
from scipy.stats import ttest_1samp,binom

def check_local(r,m,k,x,y):
    f=f'{r}_{m}_{k}.npz'
    with np.load(OUT/('s_'+f))as z:
        t,v,U,lam=[z[name]for name in ('t','v','U','lam')]
        b,e,seed=float(z['beta']),float(z['eta']),int(z['seed'])
    G,H=proj(t,x,y,U,lam)
    for i in [0,129,444,1001]:
        g,base=st.base(t,x[i:i+1],y[i:i+1])
        hi=np.column_stack([st.derivative(q,base,x[i:i+1])[0]for q in U.T])
        assert np.max(abs(U.T@g-G[i]))<1.e-9
        assert np.max(abs(U.T@hi-H[i]))<1.e-9
    vel=U.T@v
    with np.load(OUT/('p_'+f))as pr:
        maxerr=0.
        for d,method in [(1,'single'),(8,'multi')]:
            hh=H[:,:d,:d];g=G[:,:d]
            T=np.concatenate((hh,g[:,:,None]),axis=2)
            mean=T.mean(0)
            W=T-mean
            # Reorder coordinates as (constant, displacement, velocity).
            reorder=np.r_[np.arange(1,d+1),0]
            B=np.vstack((np.zeros((1,d)),np.eye(d),np.eye(d)))
            A=np.eye(2*d+1)
            A[1:,d+1:]=b*B[1:]
            A[:,reorder]-=e*B@mean
            V=np.zeros_like(A)
            V[1:d+1,1:d+1]=.5*mean[:,:d]
            V[1:d+1,0]=V[0,1:d+1]=.5*mean[:,d]
            ini=np.r_[1.,np.zeros(d),vel[:d]]
            off=ini.copy();off[d+1]=0.
            vals=[]
            for h in range(32):
                tmp=W.transpose(0,2,1)@(B.T@V@B)@W
                V=A.T@V@A
                V[np.ix_(reorder,reorder)]+=e*e/32*tmp.mean(0)
                vals.append(ini@V@ini-off@V@off)
            err=np.max(abs(np.asarray(vals)-pr[method]))
            assert np.allclose(vals,pr[method],rtol=2.e-9,atol=1.e-10)
            maxerr=max(err,maxerr)
            if d==1 and (r,m,k)==(14,2,750):
                a=1+b-e*lam[0]
                noise=H[:,0,0].var()/32
                M=np.array([[a*a+e*e*noise,-2*a*b,b*b],[a,-b,0.],[1.,0.,0.]])
                print('outlier',a,lam[0],noise,'rho exact',max(abs(np.linalg.eigvals(M))),'single gain',vals[-1],'eight',pr['multi'][-1])
    ids=np.random.default_rng(seed).integers(len(x),size=(32,128,32))
    with np.load(OUT/('y_'+f))as z:
        ytrain=z['train'].astype(float)
        err=0.
        for arm,zv in enumerate([v,v-U[:,0]*(v@U[:,0])]):
            state=t.copy()
            for h in range(32):
                j=ids[h,0]
                zv=b*zv-e*st.base(state,x[j],y[j])[0]
                state=state+zv
                probs=st.base(state,x,y)[1][1]
                val=-(np.log(probs)*y).sum()/len(y)
                err=max(err,abs(val-ytrain[h,arm,0]))
    assert err<1e-4
    print('checked',f,'backward vs forward',maxerr,'cpu vs gpu',err)
def phase_example():
    beta=.9;c=.5;a=1+beta-c
    x=np.ones(2);old=np.array([.5,1.])
    diff=[]
    for i in range(3):
        x,old=a*x-beta*old,x
        diff.append(x[0]**2-x[1]**2)
    assert diff[0]>0 and diff[2]<0
    print('phase example',diff)
    def L(x):return x**4/36+x**3/6+x*x/2+1.5*x
    for a in [.01,.002]:
        x1=-a*np.array([-1,1,-1,1])
        x2=x1+.5*x1-(x1**3/9+x1**2/2+x1+1.5)-a*np.array([1,1,-1,-1])
        z=(L(x2).mean()-L(-1.5))/a**2
        assert abs(z+7/32)<.001
        print('strongly convex nonlinear example',a,z)

def policy():
    with (OUT/'comparisons.csv').open(encoding='utf8')as f:rows=list(csv.DictReader(f))
    goals={}
    for r in range(20):
        for m in range(3):
            for k in (50,250,750):
                f=f'{r}_{m}_{k}.npz'
                with np.load(OUT/('p_'+f))as p,np.load(OUT/('y_'+f))as y:
                    a=y['test'].astype(float)
                    for h in ['last','avg']:
                        def get(v):return v[-1]if h=='last'else v.mean(axis=0)
                        action={'off':1,'keep':0}
                        for name in ('add','single','multi','det','phase'):action[name]=int(get(p[name])>0.)
                        for method,j in action.items():
                            key=(r,h,method)
                            goals[key]=goals.get(key,0.)+get(a) [j].mean()/9
    ps=[];sg=[]
    for z in rows:
        # Use a per-checkpoint difference, retaining exact zeros for identical decisions.
        d=np.array([goals[r,z['h'],z['base']]-goals[r,z['h'],z['method']]for r in range(20)])
        assert abs(d.mean()-float(z['gain']))<1.e-12
        win=(d>0).sum();loss=(d<0).sum()
        assert int(z['win'])==win and int(z['loss'])==loss
        ps.append(ttest_1samp(d,0.).pvalue)
        sg.append(min(1,2*binom.cdf(min(win,loss),win+loss,.5)))
    def holm(p):
        i=np.argsort(p)
        x=np.maximum.accumulate(np.array(p)[i]*np.arange(len(p),0,-1))
        return np.minimum(x[np.argsort(i)],1.)
    for z,p,s in zip(rows,holm(ps),holm(sg)):
        assert np.allclose([p,s],[float(z['t_p_adj']),float(z['sign_p_adj'])],atol=1e-9)
        direct=np.sign(float(z['gain']))
        approved=max(p,s)<.05 and direct==np.sign(int(z['win'])-int(z['loss']))
        assert int(z['pass_both'])==(int(direct)if approved else 0)
    print('independent primary comparisons',len(rows),'PASS')
if __name__=='__main__':
    x,y,*_=data()
    phase_example()
    for r,m,k in [(0,0,50),(0,1,250),(0,2,750),(14,2,750),(19,2,750)]:check_local(r,m,k,x,y)
    policy()
