"""Linear unbiased cross-phase moments with stationary colored disturbances.

Each cell contains a real product of one lag from each order. The two
endpoints of different orders must occupy disjoint measurement frames.
"""
from rotorx_resonant import *
def layout(m,h,kinds):
    delta=2*m-2
    bank={'direct':(0,2),'both':(-delta,0,2),'full':tuple(range(-delta,h-delta))}
    rows=[];keys=[]
    for k in bank[kinds]:
        l=k+delta
        for i in range(h-l):
            for j in range(max(0,-k),min(h,h-k)):
                if {i,i+l}&{j,j+k}:continue
                left=min(j,j+k);right=max(j,j+k)
                overlap=max(0,min(i+l,right)-max(i,left))
                if k==0 and i<j<i+l:overlap=-1
                if l==0 and left<i<right:overlap=-1
                rows.append((l,k,i,j))
                # Row/column centering cancels all pure one-band terms,
                # including first-order boundary fluctuations.
                keys.append([('row',k,i),('col',k,j),('nuisance',j-i),('signal',k,overlap)])
    labels=sorted(set(t for r in keys for t in r))
    matrix=np.zeros((len(labels),len(rows)))
    for j,z in enumerate(keys):
        for key in z:matrix[labels.index(key),j]=1.
    goal=np.zeros(len(labels))
    goal[labels.index(('signal',2,1))]=1.
    goal[labels.index(('signal',2,0))]=-1.
    return np.array(rows),matrix,goal
@lru_cache(None)
def design(m,h=H,kinds='full'):
    table,A,b=layout(m,h,kinds)
    u,s,t=np.linalg.svd(A,full_matrices=True)
    rank=int(np.sum(s>1.e-9))
    w=t[:rank].T@((u[:,:rank].T@b)/s[:rank]);Z=t[rank:].T.copy()
    if max(abs(A@Z).max(),abs(A@w-b).max())>1.e-10:raise ArithmeticError('infeasible')
    return table,A,b,w,Z
@lru_cache(None)
def coefficients(m,h=H,kinds='full'):
    table,A,b,w,Z=design(m,h,kinds)
    l,k,i,j=table.T
    I=np.eye(h)
    rx=I[i+l]+I[i];px=I[i+l]-I[i]
    ry=I[j+k]+I[j];py=I[j+k]-I[j]
    lag=l-m*k
    return rx,px,ry,py,lag
def covariance(m,h=H,kinds='full',ratio=1.,drift=1.6,rho=0.):
    rx,px,ry,py,lag=coefficients(m,h,kinds)
    I=np.eye(h)
    K=np.minimum.outer(np.arange(h),np.arange(h))
    A=I+ratio*K;B=I+ratio*m*m*K;C=ratio*m*rho*K
    x=rx@rx.T;y=ry@ry.T
    u=px@A@px.T;v=py@B@py.T;p=px@C@py.T
    sum_=np.sinc(np.add.outer(lag,lag)*(drift/np.pi))
    diff=np.sinc(np.subtract.outer(lag,lag)*(drift/np.pi))
    return .5*((sum_+diff)*(x*y+u*v+p*p.T)+(diff-sum_)*(x*v+u*y))
@lru_cache(None)
def weights_graph(m,h=H,kinds='full',ratio=1.,drift=1.6,rho=0.,reg=1.e-5):
    cells,A,b,w,Z=design(m,h,kinds)
    if ratio is None:return w
    V=covariance(m,h,kinds,ratio,drift,rho)
    G=Z.T@V@Z;d=Z.T@V@w
    penalty=reg*np.trace(G)/len(G)
    v=w-Z@np.linalg.solve(G+penalty*np.eye(len(G)),d)
    if np.max(abs(A@v-b))>1.e-10:raise ArithmeticError('bias')
    return v
@lru_cache(None)
def bank(m,h):
    options={'euclidean':(None,), 'white':(0.,),'balanced':(1.,),'fast':(10.,),
             'slow':(.1,),'narrow':(1.,.2),'aligned':(1.,0.),'common':(1.,1.6,1.)}
    return {name:np.column_stack([weights_graph(m,h,name,*o)for o in options.values()])
          for name in ('direct','both','full')},list(options)
def evaluate(x,y,m):
    n,h,p=x.shape
    B,columns=bank(m,h)
    result={}
    for name,weights0 in B.items():
        cells=design(m,h,name)[0]
        v=np.zeros((n,weights0.shape[1]))
        # At every lag center both averages before multiplication. This
        # is identically the same operator and avoids subtractive errors.
        for k in np.unique(cells[:,1]):
            select=cells[:,1]==k
            l=k+2*m-2
            X=links(x,l).sum(2)
            Y=links(y,abs(k)).sum(2)
            if k<0:Y=Y.conj()
            X-=X.mean(1,keepdims=True);Y-=Y.mean(1,keepdims=True)
            i,j=cells[select,2:].T
            Z=(X[:,i]*Y[:,j+min(k,0)].conj()).real
            v+=Z@weights0[select]
        result.update({name+'_'+key:z for key,z in zip(columns,v.T)})
    return result
def verify():
    rng=np.random.default_rng(2316200000)
    rows=[]
    for m in (2,3,4):
        x=char(rng.normal(size=(12,H,2)))*rng.lognormal(size=(12,H,2))
        y=char(rng.normal(size=(12,H,3)))*rng.lognormal(size=(12,H,3))
        pred=evaluate(x,y,m)
        for name in ('direct','both','full'):
            cells,A,b,w,Z=design(m,H,name)
            l,k,i,j=cells.T
            X=(x[:,i+l]*x[:,i].conj()).sum(2)
            Y=(y[:,j+k]*y[:,j].conj()).sum(2)
            z=(X*Y.conj()).real
            V=covariance(m,H,name,1.,1.6,0.)
            minimum=np.min(np.linalg.eigvalsh(V))
            if minimum<-1.e-6:raise ArithmeticError('negative covariance')
            B,keys=bank(m,H)
            p=B[name]
            err=max(abs(pred[name+'_'+key]-z@v).max()for key,v in zip(keys,p.T))
            if err>1.e-9:raise ArithmeticError('cross product')
            a=V@p
            rows.append(dict(m=m,key=name,rows=len(cells),rank=len(cells)-Z.shape[1],null=Z.shape[1],
                        minimum=minimum,error=err,constraint=abs(A@p-b[:,None]).max(),
                        **{key:q@v for key,q,v in zip(keys,a.T,p.T)}))
            print(m,name,len(cells),Z.shape[1],err,'var',round(rows[-1]['balanced'],3),flush=True)
    write('graph_check',rows)
if __name__=='__main__':verify()
