"""Faster star-factor inference for many candidate neighbors; independent algebra checks."""
from graphchallenge_mixture import *
from math import exp,log
@njit
def _sum(E,nbr,rev,steps,damp):
    b,n,K=E.shape
    w=n-1
    out=np.empty((b,n*(n-1)//2))
    incoming=np.zeros((n,w));incoming[:]=0.
    val=np.empty((n,w))
    fields=np.empty(K)
    odds=np.empty(w)
    q=np.empty(K)
    for u in range(b):
        incoming.fill(0.)
        for r in range(steps):
            for i in range(n):
                fields[0]=0.
                k=1
                for j in range(w):
                    for m in range(k):
                        fields[k+m]=fields[m]+incoming[i,j]
                    k*=2
                high=-1.e300
                for m in range(K):
                    fields[m]+=E[u,i,m]
                    high=max(fields[m],high)
                for m in range(K):q[m]=exp(fields[m]-high)
                k=1
                for j in range(w):
                    on=0.;off=0.
                    for a in range(0,K,2*k):
                        on+=q[a+k]
                        off+=q[a]
                        q[a]+=q[a+k]
                    val[i,j]=log(max(1.e-30,on/(on+off)))-log(max(1.e-30,off/(on+off)))-incoming[i,j]
                    k*=2
            for i in range(n):
                for j in range(w):
                    incoming[i,j]+=damp*(val[nbr[i,j],rev[i,j]]-incoming[i,j])
        k=0
        for i in range(n):
            for j in range(i+1,n):
                out[u,k]=val[i,j-1]+val[j,i]
                k+=1
    return out
def fastbp(E,n,steps=8,damp=.75):
    if E.shape[1:]!=(n,1<<(n-1)) or n<2:raise ValueError('Invalid node potentials')
    nbr,rev,_=pairs(n)
    return _sum(E,nbr,rev,steps,damp)
def verify():
    rows=[]
    for n in (2,4,5,10):
        rng=np.random.default_rng(1880990000+n)
        for scale in (1.,20.):
            E=rng.normal(size=(32,n,1<<(n-1)))*scale
            x=fastbp(E,n);ref=bp(E,n)
            diff=abs(ref-x).max()
            assert diff<1.e-10
            rows.append(dict(n=n,scale=scale,maxerr=diff))
    save('graphchallenge_bpcheck',rows)
    print(rows)
if __name__=='__main__':verify()
