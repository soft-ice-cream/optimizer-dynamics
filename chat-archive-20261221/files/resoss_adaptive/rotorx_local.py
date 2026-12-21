"""Within-record differences of lag products and analytic local variance."""
from rotorx_core import *
from functools import lru_cache
@lru_cache(None)
def cells(h=H):
    return np.array([(l,k,t)for l in range(1,h//2)for k in range(l+1,h-l)for t in range(h-l-k)])
def products(x,matrix=False):
    # Products of measured vector records, not unit phases.
    n,h,p=x.shape
    if h!=H or not np.iscomplexobj(x)or not np.isfinite(x).all():raise ValueError
    l,k,t=cells(h).T
    u=x[:,t+l];v=x[:,t];r=x[:,t+l+k];s=x[:,t+k]
    dot=lambda a,b:np.einsum('nlp,nlp->nl',a,b.conj())
    D=.5*abs(dot(u,v)-dot(r,s))**2
    if not matrix:return D
    norm=lambda z:dot(z,z).real
    F=.5*(norm(u)*norm(v)+norm(r)*norm(s))-np.real(dot(u,r)*dot(s,v))
    if F.min()<-1.e-9:raise ArithmeticError(F.min())
    return D,F
@lru_cache(None)
def graph(start=1,end=3,h=H):
    l,k,t=cells(h).T
    V=np.unique(k)
    # The first coordinate is +D_end -D_start.
    A=np.column_stack([(l==j)for j in np.unique(l)]+[(k==j)for j in V]).astype(float)
    w=np.zeros(len(A))
    count=0
    for v in V:
        a=(l==start)&(k==v);b=(l==end)&(k==v)
        if not a.any()or not b.any():continue
        # Each K has equal total mass. Use common valid time origins.
        r=(t<=t[b].max())
        w[b]+=1./b.sum()
        w[a&r]-=1./(a&r).sum()
        count+=1
    if not count:raise ValueError('short history')
    w/=count
    e=np.zeros(A.shape[1]);e[start-1]=-1.;e[end-1]=1.
    if not np.allclose(A.T@w,e):raise ArithmeticError('stencil')
    u,s,_=np.linalg.svd(A,full_matrices=True)
    rank=np.sum(s>1.e-10)
    Z=u[:,rank:]
    assert rank==A.shape[1]-1 and abs(A.T@Z).max()<1.e-11
    return A,w,Z
@lru_cache(None)
def local_covariance(ratio=0.,h=H):
    l,k,t=cells(h).T
    D=np.eye(h)
    R=D[t]+D[t+l]-D[t+k]-D[t+k+l]
    P=-D[t]+D[t+l]+D[t+k]-D[t+k+l]
    K=np.minimum.outer(np.arange(h),np.arange(h))
    assert np.allclose(np.diag(P@K@P.T),2*l)
    V=.5*((R@R.T)**2+(P@(D+ratio*K)@P.T)**2)
    return R,P,V
def calibrate(v,w,Z,ridge=1.e-6):
    # Solve in the exact null space of the unbiasedness constraints.
    s=Z.T@v@Z
    reg=max(1.e-15,ridge*np.trace(s)/len(s))
    return w-Z@np.linalg.solve(s+reg*np.eye(len(s)),Z.T@v@w)
@lru_cache(None)
def analytic(ratio=1.,start=1,end=3):
    A,w,Z=graph(start,end);_,_,v=local_covariance(ratio)
    q=calibrate(v,w,Z,1.e-8)
    if not np.allclose(A.T@q,A.T@w):raise ArithmeticError
    return q
def fit(D,reg=.04):
    A,w,Z=graph()
    return calibrate(D.T@D/len(D),w,Z,reg)
def crossfit(D,reg=.04):
    y=np.zeros(len(D));i=np.arange(len(D))%2==0
    y[i]=D[i]@fit(D[~i],reg)
    y[~i]=D[~i]@fit(D[i],reg)
    return y
def summaries(D):
    out={}
    for k in (1,2,3):
        w=graph(k,k+2)[1]
        out['g'+str(k)]=D@w
        out['a'+str(k)]=D@analytic(1.,k,k+2)
    for j in ('g','a'):
        x,y,z=(out[j+str(k)]for k in (1,2,3))
        out[j+'12']=x-y;out[j+'23']=y-z;out[j+'123']=x-2.*y+z
    return out
def theoretical():
    A,w,Z=graph()
    k=np.minimum.outer(np.arange(H),np.arange(H))
    c=2.*np.trace(k@k)
    rows=[]
    for r in (0.,.1,1.,10.,100.):
        v=local_covariance(r)[-1]
        z=analytic(r)
        w0=analytic(0.);v1=analytic(1.)
        row=dict(ratio=r,n=len(A),rank=np.linalg.matrix_rank(v),controls=len(Z.T),
           uniform=w@v@w,optimal=z@v@z,white=w0@v@w0,balanced=v1@v@v1,
           max_weight=max(abs(z)),null=abs(A.T@(w-z)).max(),bound=16./c)
        rows.append(row)
    write('local_variance',rows)
    return rows
if __name__=='__main__':
    for row in theoretical():print(row)
