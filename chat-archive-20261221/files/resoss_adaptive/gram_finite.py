"""Development controls and finite-window calibration with identical features."""
from gram_dev import *
from gram_sensor import correction,law
from period_core import draws
def main_data(i,count,extra=False):
    K,m,la=CASES[i]
    old=load(ROOT/'gram_cache'/f'probe_{i}_{count}.npz')
    size=2**int(np.log2(min(256,16384//K)))
    ls=[]
    for j in range(count//size):
        t=old['t'][j*size:(j+1)*size]
        d=draws(size,K,m,3070000000+i*20000+j)
        a,b,c,e=correction(d,m,la,t)
        ls.append(dict(A=a,X=b,W=c,R=e))
    return old,{k:np.concatenate([z[k]for z in ls])for k in ls[0]}
def center(v):return v-v.mean(0)
def reduce(v,T,s,w):
    return (v@np.linalg.inv(s))@w
def matrix_cf(u,y,M,penalty=.1):
    """Ridge projection in the population loss metric, pooling output directions."""
    # u shape [n,coordinates,p]; each coordinate is a vector control.
    n=len(y)
    P=np.linalg.inv(M)
    x=(u-u.mean(0))
    a=np.einsum('nkp,nlp->kl',x@P,x)
    b=np.einsum('nkp,np->k',x@P,y-y.mean(0))
    q=np.maximum(1.e-10,np.diag(a))
    return np.linalg.solve(a+penalty*np.diag(q),b)
def cv_test(d,li,methods):
    T,S=d['T'],d['A']
    s=S.mean(0);w=np.linalg.solve(s,T.mean(0))
    rr=T-S@w;var=influence(T,S,w,s)[0]
    n=len(T)
    # Display the influence of the cross-fitted estimating equation.
    for name,form in methods:
        buckets=[]
        for i in range(2):
            a=slice(n//2)if i==0 else slice(n//2,None)
            b=slice(n//2,None)if i==0 else slice(n//2)
            I=S[a].mean(0);v=np.linalg.solve(I,T[a].mean(0))
            opts=[]
            for k in form:
                x=li[k]
                opts.append(x if x.ndim==2 else -x@v)
            U=np.stack(opts,1)
            t=matrix_cf(U[a],T[a]-S[a]@v,I,.05)
            buckets.append((U[b].transpose(0,2,1)@t))
        val=np.concatenate(buckets[::-1])
        yield name,influence(T-val,S,w,s)[0]
def dev(worker=0,total=1,count=4096):
    rows=[]
    for i,(K,m,la)in enumerate(CASES):
        if i%total!=worker:continue
        d,z=main_data(i,count)
        T=d['T'];S=d['A']
        s=S.mean(0);w=np.linalg.solve(s,T.mean(0))
        A,X,W,R=[z[k]for k in ('A','X','W','R')]
        U,V=law(K,m,la)
        ref=np.linalg.solve(U,V)
        tag=dict(i=i,K=K,m=m,la=la,n=count,loss=w@s@w,proxy=(ref-w)@s@(ref-w))
        num={}
        def savev(k,x):
            if np.ndim(x)==0:t=x
            else:t=influence(T-x,S,w,s)[0]
            num[k]=float(t)
            rows.append(dict(**tag,key=k,dispersion=t))
        savev('path',T*0)
        savev('gram',W+R-(A+X)@w)
        savev('no_static',R-X@w)
        savev('no_noise',W-A@w)
        savev('skip',R)
        for k in ('teacher','process','weak','poisson','static','raw','rb'):z[k]=T-d[k]
        for k,x in cv_test(d,z,[('two',['R','X']),('all',['R','W','A','X']),('plus',['R','W','A','X','poisson','rb'])]):
            savev(k,x)
        print(i,*(round(v/num['path'],4)for v in num.values()),flush=True)
        save('gram_finite_dev_'+str(worker),rows)
if __name__=='__main__':dev(*map(int,sys.argv[1:]))
