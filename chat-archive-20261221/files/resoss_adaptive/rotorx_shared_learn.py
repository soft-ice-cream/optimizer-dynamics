"""Regression of the signed, action-weighted covariance using observed orders."""
from rotorx_resonant_data import *
from rotorx_pair_learn import basis,NODES,MASS
def bias_estimate(x,y,m):
    """Self-substitution in the colored Gaussian covariance contraction."""
    h=x.shape[1]
    def calc(a,b):
        rep={}
        def lag(k):
            if k not in rep:
                X=a[:,max(k,0):h+min(k,0)]
                Y=b[:,max(-k,0):h-max(k,0)]
                rep[k]=np.einsum('nti,ntj->nij',X,Y.conj())/X.shape[1]
            return rep[k]
        sums={}
        def f(d):
            if d not in sums:
                A=lag(2*m-2-d);B=lag(-d)
                sums[d]=np.einsum('nij,nij->n',A,B.conj()).real
            return sums[d]
        return np.mean([f(-1)-f(d)-f(-1-p)+f(d-p)for t,p,d in designs(m,h)],axis=0)
    return .5*(calc(x,y)+calc(x[:,::-1],y[:,::-1]))
def phase_only(x,y,m):
    h=x.shape[1];n=len(x)
    def compare(a,b):
        X=unit(links(a,2*m).sum(2));Y=unit(links(b,2).sum(2))
        t,p,d=designs(m,h).T
        return ((X[:,t]-X[:,t+p])*(Y[:,t-1]-Y[:,t+d]).conj()).real
    return np.concatenate([compare(x,y),compare(x[:,::-1],y[:,::-1])],axis=1)
def interleaved(x,y):
    def imu(z):
        run=unit(links(z,2).sum(2))
        return (run[:,2:]*run[:,:-2].conj()).imag
    X=imu(x);Y=imu(y)
    def co(k):return .5*(np.mean(X[:,:-k]*Y[:,k:],1)+np.mean(X[:,k:]*Y[:,:-k],1))
    return .5*(co(1)-co(3))
def tools(x,y,m):
    a=candidates(x,y,m)
    h=x.shape[1]
    curves=a.pop('full').real
    w,V=design_weight(m,h)
    z=phase_only(x,y,m)
    v={k:q.real for k,q in a.items()}
    v['bias_plugin']=v['nocorrection']-bias_estimate(x,y,m)
    v.update(physical=curves@w,white=curves@design_weight(m,h,0.)[0],
             fast=curves@design_weight(m,h,10.)[0],phase=z.mean(1),phase_physical=z@w,
             interleaved=interleaved(x,y),responses=curves)
    # Sensor matched terms with the same expected channel gain in these designs.
    p=x.shape[2]
    X=x.transpose(0,2,1).reshape(-1,h,1);Y=y.transpose(0,2,1).reshape(-1,h,1)
    matched=observed(X,Y,m)[:,:,0].real
    v['channel']=(matched[:,:,0]-matched[:,:,1]).reshape(len(x),p,-1).mean((1,2))*p*p
    return v
def controller(c,m,h,mode):
    n,d=c.shape
    G=c.T@c/n
    if mode=='physical_fit':
        w,V=design_weight(m,h)
        if np.trace(G)<1.e-16:return w
        prior=V*np.trace(G)/np.trace(V)
        A=.85*G+.15*prior+np.eye(d)*.002*np.trace(G)/d
    else:
        ridge={'ordinary_fit':.15,'flat_fit':.002}[mode]
        A=G+np.eye(d)*max(1.e-16,ridge*np.trace(G)/d)
    w=np.linalg.solve(A,np.ones(d))
    return w/w.sum()
def crossfit(x,m,h,mode):
    y=np.empty(len(x));half=np.arange(len(x))%2==0
    for a in (half,~half):y[a]=x[a]@controller(x[~a],m,h,mode)
    return y
def data(n,m,q,noise,law,kind,sign,seed,h):
    rng=np.random.default_rng(seed)
    observations=[]
    for sl in parts(n,256):
        u,x,y=model(sl.stop-sl.start,m,rng,q,noise,law,sign,kind,h=h)
        a=tools(x,y,m)
        observations.append(dict(u=u,**a))
    values=mixed(observations)
    u=values.pop('u')
    C=values.pop('responses')
    for mode in ('physical_fit','ordinary_fit','flat_fit'):values[mode]=crossfit(C,m,h,mode)
    if not np.isfinite(np.array(list(values.values()))).all():raise ArithmeticError
    return u,values
def fit_net(u,y,q,seed,epochs=96,width=16):
    """Fit all label variants separately with shared initialization."""
    rng=np.random.default_rng(seed)
    n,k=y.shape
    # Normalization uses training observations only and is undone at output.
    scale=np.maximum(np.sqrt(np.mean(y*y,axis=0)),1.e-12)
    y=y/scale
    p=np.broadcast_to(np.r_[rng.standard_normal(width),rng.uniform(-1.,1.,width),
                           np.zeros(width+2)],(k,3*width+2)).copy()
    mu=np.zeros_like(p);nu=mu.copy()
    def forward(t):
        a=np.tanh(t[None,:,None]*p[:,None,:width]+p[:,None,width:2*width])
        out=p[:,[-1]]+t[None]*p[:,[-2]]+np.einsum('ki,kni->kn',p[:,2*width:-2],a)/np.sqrt(width)
        return a,out
    for epoch in range(1,epochs+1):
        a,f=forward(u)
        r=(f-y.T)/n
        slope=(1.-a*a)*r[:,:,None]*p[:,None,2*width:-2]/np.sqrt(width)
        grad=np.column_stack([np.einsum('n,kni->ki',u,slope),slope.sum(1),
               np.einsum('kn,kni->ki',r,a)/np.sqrt(width),r@u,r.sum(1)])
        grad[:,2*width:-2]+=.0005*p[:,2*width:-2]
        mu=.9*mu+.1*grad
        nu=.999*nu+.001*grad**2
        step=.015*(1.+np.cos(np.pi*epoch/epochs))*.5
        p-=step*(mu/(1.-.9**epoch))/(np.sqrt(nu/(1.-.999**epoch))+1.e-8)
    return forward(q)[1].T*scale
def estimate(u,y,nets,seed):
    keys=list(y)
    R=np.column_stack([y[k]for k in keys])
    X=basis(u);F=basis(NODES)
    params=np.linalg.solve(X.T@X+len(X)*.00001*np.eye(X.shape[1]),X.T@R)
    predictions=dict(zip(keys,(F@params).T))
    # The same labels are also fit by a single linear trend and a tanh MLP.
    Q=X[:,:2];beta=np.linalg.solve(Q.T@Q+len(X)*.00001*np.eye(2),Q.T@R)
    predictions.update({'linear_'+k:v for k,v in zip(keys,(F[:,:2]@beta).T)})
    predictions['zero']=np.zeros(len(NODES))
    if nets:
        Y=np.column_stack([y[k]for k in nets])
        nn=fit_net(u,Y,NODES,seed)
        predictions.update({'net_'+k:v for k,v in zip(nets,nn.T)})
    return predictions
def trial(n,m,q,noise,law,kind,sign,seed,h=H,nets=()):
    u,a=data(n,m,q,noise,law,kind,sign,seed,h)
    p=estimate(u,a,nets,seed)
    true=target(NODES,q,m,sign,kind,law)
    out={}
    for k,v in p.items():
        z=v-true
        out[k]=dict(risk=MASS@(z*z),mae=MASS@abs(z),bias=MASS@z,
           slope=MASS@(NODES*v),actual_slope=MASS@(NODES*true))
    return out
PILOT=(('white',.01,.04),('white',.01,.4),('colored',.01,.04),('colored',.01,.2),
       ('colored',.01,.4),('colored',.06,.15),('window',.03,.15),('jitter',.01,.1),('improper',.01,.35))
def pilot():
    rows=[]
    for m in (2,3,4):
        for j,(law,q,noise)in enumerate(PILOT):
            start=time.perf_counter()
            v=[]
            for i in range(8):
                seed=2316010000+1000*m+20*j+i
                r=trial(768,m,q,noise,law,'mixed',2*(i%2)-1,seed)
                v.append(r)
            summary={k:np.mean([a[k]['risk']for a in v])for k in v[0]}
            for k,x in summary.items():rows.append(dict(m=m,law=law,q=q,noise=noise,key=k,risk=x))
            print(m,j,law,round(time.perf_counter()-start,1),sorted(summary,key=summary.get)[:3],
                'ours/rivals',round(summary['physical']/summary['centered'],3),
                 round(summary['physical']/summary['phase'],3),flush=True)
    write('shared_pilot',rows)
if __name__=='__main__':pilot()
