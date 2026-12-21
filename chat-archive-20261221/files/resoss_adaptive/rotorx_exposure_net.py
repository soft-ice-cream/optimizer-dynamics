"""Neural comparison at equal scalar inputs, architecture and label budget.

Only the observed design u determines the fixed features. Training and
prediction use the same basis. A fixed grid of training inputs allows
exact weighted updates for the rounded input, minimizing overhead.
"""
from rotorx_exposure import *

AUX=('dx','dy','xx','yy','xy','both')
def compressed(u,y,kind,count=128):
    if np.any(abs(u)>1.):raise ValueError('control outside the design')
    b=np.clip(np.floor(.5*(u+1.)*count).astype(int),0,count-1)
    grid=2.*(np.arange(count)+.5)/count-1.
    total=np.bincount(b,minlength=count)
    keep=total>0
    values=np.column_stack([np.bincount(b,weights=v,minlength=count)for v in y.T])
    scale=np.maximum(np.sqrt(np.mean(y*y,axis=0)),1.e-14)
    T=(values[keep]/total[keep,None]/scale).T
    X=model.bases(grid[keep],kind)
    return X,total[keep]/len(u),T,scale,grid[b]
def forward(X,W,width):
    dim=X.shape[1]
    A=W[:,:dim*width].reshape(len(W),dim,width)
    B=W[:,dim*width:-dim]
    C=W[:,-dim:]
    H=np.tanh(X@A)
    F=np.einsum('ih,ijh->ij',B,H)/np.sqrt(width)+C@X.T
    return F,H
def gradient(X,p,T,W,width,decay=.001):
    F,H=forward(X,W,width)
    d=X.shape[1]
    B=W[:,d*width:-d]
    r=(F-T)*p
    q=(1.-H*H)*r[:,:,None]*B[:,None,:]/np.sqrt(width)
    a=(X.T@q).reshape(len(W),-1)
    b=np.einsum('ij,ijh->ih',r,H)/np.sqrt(width)+decay*B
    c=r@X
    return np.column_stack([a,b,c])
def initial(X,nets,seed,width):
    rng=np.random.default_rng(seed)
    d=X.shape[1]
    init=rng.normal(size=(d,width))/np.sqrt(d)
    return np.tile(np.r_[init.ravel(),np.zeros(width+d)],(nets,1))
def train_net(u,y,kind,seed,nodes,epochs=96,width=12,count=128):
    X,p,T,scale,_=compressed(u,y,kind,count)
    W=initial(X,len(T),seed,width)
    mu=np.zeros_like(W);nu=np.zeros_like(W)
    for i in range(1,epochs+1):
        g=gradient(X,p,T,W,width)
        mu=.9*mu+.1*g;nu=.999*nu+.001*g*g
        lr=.0125*(1.+np.cos(np.pi*i/epochs))
        W-=lr*(mu/(1.-.9**i))/(np.sqrt(nu/(1.-.999**i))+1.e-8)
    return forward(model.bases(nodes,kind),W,width)[0].T*scale
def estimate(u,y,kind,seed,nets):
    base=model.fit(u,y,kind,(),seed)
    if not nets:return base,{}
    Y=np.column_stack([y[k]for k in nets])
    F=train_net(u,Y,kind,seed,model.NODES)
    return base,dict(zip(nets,F.T))
def readout(u,y,meta,m,kind,seed,nets=()):
    b,z=estimate(u,y,kind,seed,nets)
    b.update(restored(b,meta,m))
    if nets:
        z.update(restored(z,meta,m))
        b.update({'net_'+k:v for k,v in z.items()if k not in AUX})
    return {k:v for k,v in b.items()if k not in AUX}
def check():
    rng=np.random.default_rng(2316996000)
    rows=[]
    for kind in ('mixed','action'):
        n=4096;width=12;k=24
        u=rng.uniform(-1.,1.,n)
        q=rng.normal(size=(n,k))
        q+=np.sin(np.pi*u)[:,None]
        X,p,T,scale,g=compressed(u,q,kind)
        W=initial(X,k,2316996001,width)+rng.normal(size=(k,width*(X.shape[1]+1)+X.shape[1]))*.1
        v=rng.normal(size=W.shape);v/=np.linalg.norm(v)
        def objective(theta):
            F=forward(X,theta,width)[0]
            return .5*np.sum((F-T)**2*p)+.0005*np.sum(theta[:,X.shape[1]*width:-X.shape[1]]**2)
        grad=gradient(X,p,T,W,width)
        finite=(objective(W+v*1.e-5)-objective(W-v*1.e-5))/2.e-5
        error=abs(np.sum(v*grad)-finite)
        full=gradient(model.bases(g,kind),np.ones(n)/n,(q/scale).T,W,width)
        compress=abs(full-grad).max()
        begin=time.perf_counter();z=train_net(u,q,kind,2316996001,model.NODES)
        elapsed=time.perf_counter()-begin
        z0=train_net(u,q[:,:1],kind,2316996001,model.NODES)
        batch=abs(z[:,0]-z0[:,0]).max()
        rows.append(dict(kind=kind,n=n,width=width,outputs=k,seconds=elapsed,compress=compress,
                        batch=batch,derivative=error))
        print(rows[-1],flush=True)
        if max(batch,compress,error)>1.e-8:raise ArithmeticError('network')
    write('exposure_net_check',rows)
if __name__=='__main__':check()
