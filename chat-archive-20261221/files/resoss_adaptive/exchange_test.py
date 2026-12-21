"""Held-out, groupwise randomization tests using disjoint training and test streams."""
from exchange import *
from scipy.stats import binomtest,norm
from scipy.spatial.distance import pdist,squareform

N=131072
def nets():
    I,y=training(32768,60000000)
    ref=basic(I)['slope'][:,0]
    ms={};clock=[]
    for odd in [False,True]:
        for k in ['flow','cross','cca','cross_clean','self_clean','wrong']:
            ts=time.perf_counter()
            key=k+('_odd' if odd else '')
            ms[key]=[]
            for j in range(3):
                m=train(I,y,k,60100000+j,odd)
                pred=predict(m,I)
                scale=pred.std(0)
                if k=='cca' and inner(pred[:,0],ref-ref.mean())<0:scale*=-1.
                ms[key].append((m,scale))
            clock.append(dict(key=key,training_seconds=time.perf_counter()-ts))
            print(key,round(clock[-1]['training_seconds'],2),flush=True)
    save('exchange_times',clock)
    return ms,linear_cca(I,False),linear_cca(I,True)
def transform(X,trained):
    ms,v,u=trained
    h=basic(X)
    for key,w in [('linear',v),('linear_odd',u)]:
        h[key]=np.einsum('ijk,jk->ik',X,w)
    for key,models in ms.items():
        h[key]=np.mean([predict(m,X)/scale for m,scale in models],axis=0)
    assert all(np.isfinite(r).all() for r in h.values())
    return h
def gram(x):
    d=pdist(x,'sqeuclidean')
    scale=max(1.e-14,np.median(d))
    k=np.exp(-.5*squareform(d)/scale)
    return k-k.mean(0)-k.mean(1,keepdims=True)+k.mean()
def kernels(x,idx):
    a,b=[gram(z) for z in x.transpose(2,0,1)]
    # Observed and randomized values use identical reductions.
    return np.einsum('ij,kij->k',a,b[idx[:,:,None],idx[:,None,:]])
def count(v):
    return (1+np.sum(v[1:]>=v[0],axis=0))/len(v)
def perms(n,r,number=99):
    idx=np.broadcast_to(np.arange(n),(number,n))
    return np.vstack((idx[0],r.permuted(idx,axis=1)))
def testgroup(X,sc,seed,h):
    n=len(X)
    idx=perms(n,np.random.default_rng(seed))
    small={key:v for key,v in sc.items() if v.ndim==2}
    small['rank']=rankdata(small['slope'],axis=0)
    small['normal_score']=ndtri((small['rank']-.5)/n)
    a=np.array(list(small.values()))
    u,v=(a-a.mean(1,keepdims=True)).transpose(2,0,1)
    # permute rows of mode two. No label-dependent transformations.
    t=np.einsum('in,kni->ki',u,v.T[idx])
    p=dict(zip(small,count(t)))
    a,b=sc['corr'].transpose(2,0,1)
    a=a-a.mean(0);b=b-b.mean(0)
    p['corr']=count(np.einsum('ij,kij->k',a,b[idx]))
    if h:
        p['hsic']=count(kernels(X-X.mean(1,keepdims=True),idx))
        p['hsic_slope']=count(kernels(sc['slope'][:,None,:],idx))
    return p
def check():
    rng=np.random.default_rng(59999999)
    x=rng.normal(size=(15,3,2))
    i=perms(len(x),rng)
    a,b=[gram(y) for y in x.transpose(2,0,1)]
    z=kernels(x,i)
    d=np.array([np.trace(a@b[o][:,o]) for o in i])
    assert abs(z-d).max()<1.e-12 and count(np.zeros(100))==1.
    assert np.all(np.sort(i,axis=1)==np.arange(len(x)))
    t=rng.normal(size=(15,2))
    s=basic(rng.normal(size=(15,12,2))**2);s['dummy']=t
    p=testgroup(x,s,9900,True)
    idx=perms(len(x),np.random.default_rng(9900))
    q=count(np.array([np.corrcoef(t[:,0],t[order,1])[0,1] for order in idx]))
    assert p['dummy']==q
    record('permutation_check',dict(hsic_error=abs(z-d).max(),p=q))
def wilson(z):
    n=len(z);p=z.mean()
    q=norm.ppf(.975)**2/n
    d=np.sqrt(q*(p*(1-p)+q/4))
    return [(p+.5*q-i*d)/(1+q) for i in (1,-1)]
def contrast(pred,tag,on,n):
    stat=[];delta=[]
    left=pred['flow']<=.05
    for key,b in pred.items():
        y=b<=.05
        lo,hi=wilson(y)
        stat.append(dict(tag=tag,on=on,n=n,method=key,groups=len(y),rate=y.mean(),low=lo,high=hi))
        if key=='flow':continue
        gap=left.astype(float)-y
        a=int((gap>0).sum());c=int((gap<0).sum())
        d,low,high=ci(gap)
        p=binomtest(a,a+c).pvalue if a+c else 1.
        delta.append(dict(tag=tag,on=on,n=n,other=key,delta=d,low=low,high=high,wins=a,losses=c,
            exact=p,primary=int(on and n==64 and key in ('slope','cross','cca')),holm=''))
    return stat,delta
def holm(rows):
    q=sorted([x for x in rows if x['primary']],key=lambda d:d['exact'])
    v=0.
    for i,r in enumerate(q):
        v=max(v,min(1.,(len(q)-i)*r['exact']))
        r['holm']=v
def evaluate():
    check()
    trained=nets()
    stats=[];deltas=[];raw={}
    for j in range(4):
        tag='stress' if j>=2 else 'std';on=j%2
        seed=61000000+1000000*j
        start=time.perf_counter()
        for n in (64,256):
            if n==64:
                results=[]
                for part in range(N//8192):
                    X=measured(8192,seed+part*1600,j>=2,bool(on))
                    sc=transform(X,trained)
                    results.append((X,sc))
                print('built',tag,on,round(time.perf_counter()-start,2),flush=True)
            vals=[]
            for X,sc in results:
                for k in range(0,len(X),n):
                    vals.append(testgroup(X[k:k+n],{a:v[k:k+n] for a,v in sc.items()},
                        seed+300000+n*1000+len(vals),n==64))
            pred={a:np.array([z[a] for z in vals]) for a in vals[0]}
            raw.update({f'{tag}_{on}_{n}_{a}':b for a,b in pred.items()})
            st,ch=contrast(pred,tag,on,n)
            stats.extend(st);deltas.extend(ch)
            print(tag,on,n,round(time.perf_counter()-start,2),
                {x['method']:round(x['rate'],4) for x in st if x['method'] in ('flow','flow_odd','slope','cross','cca','linear','hsic')},flush=True)
        save('exchange_test',stats)
        np.savez_compressed(ROOT/'exchange_p.npz',**raw)
    holm(deltas)
    save('exchange_differences',deltas)
if __name__=='__main__':evaluate()
