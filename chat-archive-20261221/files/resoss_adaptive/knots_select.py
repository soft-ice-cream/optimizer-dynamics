"""Choose angle nodes using a response covariance before seeing any conditions.
Posterior variances refer to the stated kernel, not to real physical epistemic uncertainty.
"""
from wave_serve import *
from scipy.linalg import qr,eigh
# All modes use the same universe of 161 allowed interior locations and 321 reference bins.
def cov(x,d,mode):
    h={'gaussian':.45,'kernel':1.,'wrong':1.}[mode]
    a=kernel(x,x,d,mode,h)
    return .5*(a+a.T)+np.eye(len(x))*1.e-7

def univ(G,j):
    # Best linear predictor reproducing an unknown constant. Sorted j, no target labels.
    a=G[np.ix_(j,j)]
    k=dense_solve(a,G[j],assume_a='pos').T
    v=dense_solve(a,np.ones(len(j)),assume_a='pos')
    return k+(1.-k.sum(1,keepdims=True))*(v/v.sum())[None,:]

def posterior(G,j):
    u=univ(G,j)
    return G-u@G[j]-G[:,j]@u.T+u@G[np.ix_(j,j)]@u.T

def choose_nodes(G,p,n,start=(160,),check=False):
    j=list(start)
    r=posterior(G,j)
    available=np.zeros(len(p),bool);available[80:241]=True;available[j]=False
    trace=[float(r.diagonal()@p)]
    e=0.
    while len(j)<n:
        den=r.diagonal()
        if np.any(den[available]<1.e-10):raise ArithmeticError('degenerate covariance')
        gain=(p@(r*r))/np.maximum(den,1.e-20)
        chosen=int(np.argmax(np.where(available,gain,-np.inf)))
        j.append(chosen)
        c=r[:,chosen].copy()
        r-=np.outer(c,c)/den[chosen]
        available[chosen]=False
        trace.append(r.diagonal()@p)
        e=max(e,abs(trace[-2]-trace[-1]-gain[chosen]))
        if check:
            r0=posterior(G,j)
            e=max(e,abs(r0-r).max())
    assert max(np.diff(trace),default=0.)<=1.e-10 and e<1.e-6
    return np.array(sorted(j),int),e

def deim(G,n):
    # Q-DEIM for the leading eigenvectors of the designed interior covariance.
    x=G[80:241,80:241]
    v=eigh(x,subset_by_index=(len(x)-n,len(x)-1))[1]
    piv=qr(v.T,mode='economic',pivoting=True)[2]
    return np.sort(80+piv[:n])

def balanced(G,p,n):
    # D-optimal-like comparator using only the largest residual point variance.
    a=posterior(G,[160]);ids=[160]
    while len(ids)<n:
        i=80+np.argmax(a.diagonal()[80:241])
        c=a[:,i].copy()
        a-=np.outer(c,c)/c[i]
        ids.append(i)
    return np.sort(ids)

K_METHODS=('risk','uniform','qdeim','maxvar','gauss','other','gauss_place','tilt')
@lru_cache(maxsize=2048)
def stencil(d,n,kind):
    if n not in (11,21):raise ValueError('two low tiers only')
    x,l=categories(d);p=np.exp(l)
    prior={'gauss':'gaussian','other':'wrong'}.get(kind,'kernel')
    A=cov(x,d,'gaussian' if kind=='gauss_place'else prior)
    if kind in ('risk','gauss','other','gauss_place'):
        j,_=choose_nodes(A,p,n)
    elif kind=='uniform':
        j=np.arange(80,241,160//(n-1))
    elif kind=='qdeim':
        j=deim(A,n)
    elif kind=='maxvar':
        j=balanced(A,p,n)
    elif kind=='tilt':
        q=warped(d,n)
        j=np.argmin(abs(x[:,None]-q),axis=0)
    elif kind=='extra':
        j,_=choose_nodes(A,p,n,start=tuple(range(80,241,16)))
    else:raise KeyError(kind)
    G=cov(x,d,prior)
    W=univ(G,j)
    assert np.max(abs(W[j]-np.eye(n)))<1.e-6 and np.max(abs(W.sum(1)-1.))<1.e-7 and len(set(j))==n
    W[j]=np.eye(n)
    return j,np.ascontiguousarray(W)
def design_summary(config,check=False):
    out=[]
    for group,d in config.items():
        x,lp=categories(d);G=cov(x,d,'kernel');p=np.exp(lp)
        if check:
            j,e=choose_nodes(G,p,21,check=True)
            assert np.array_equal(j,stencil(d,21,'risk')[0])
        else:e=0.
        for n in (11,21):
            for k in K_METHODS+('extra',):
                j,W=stencil(d,n,k)
                B=harmonics(x,d.m)
                v=np.sum(W*(W@G[np.ix_(j,j)]),1)-2.*np.sum(W*G[:,j],1)+G.diagonal()
                assert min(v)>-1.e-6
                h=np.sum(abs(W),axis=1)
                q=abs(W@B[j]-B).max(1)
                out.append(dict(group=group,n=n,kind=k,rank=np.linalg.matrix_rank(B[j]),
                    cond=np.linalg.cond(B[j]),error=q.max(),mean=q@p,amplification=h.max(),typical=h@p,
                    postvar=v@p,check=e,nodes=' '.join(map(str,j))))
    return out
if __name__=='__main__':
    a=design_summary(FINAL_DESIGN,True)
    save('knots_design_a',a)
    for r in a:
        if r['group']=='A5'or (r['n']==11 and r['kind']in ('risk','uniform')):
            print(r['group'],r['n'],r['kind'],r['rank'],*[round(float(r[k]),8)for k in ('mean','amplification','postvar')])
