"""Charge-two predictors and their sign-coupled, zero-interaction training control."""
from common import *
from systems import params,noise,low_independent,low_path
from exchange import B,TRAP,SLOPE,CLOCK
import action_score as sc
import harmonic_score as hs
def paths(n,seed,eps=.06,lam=1.,law='paired',stress=False,gain=0.,solver='avg'):
    """A row is an independent random draw. All variants in a row have identical innovations."""
    par=params(n,seed,stress)
    par['nonlinear'][:]=True
    k=np.random.default_rng(seed+8).uniform(.28,.96,n)*np.random.default_rng(seed+9).choice([-1.,1.],n)*lam
    obs=noise(par,seed+2,12)
    w,r=low_independent(par,seed+1,eps)
    count=int(law[5:]) if law.startswith('orbit') else 0
    signs=[1.]*count if count else {'raw':[1.],'difference':[1.,0.],'anti':[1.,-1.],'paired':[1.,-1.,0.]}[law]
    if gain>0:
        g=np.random.default_rng(seed+12)
        a=g.uniform(-gain,gain,(n,1,2))
        level=g.uniform(-gain*.5,gain*.5,(n,1,2))
        mult=np.exp(.5*(a*CLOCK[None,:,None]/11+level))
    else:mult=1.
    out=[]
    init=par['q'][:,1]-1j*par['p'][:,1]
    for j,sign in enumerate(signs):
        par['kappa']=k*sign
        par['nonlinear'][:]=sign!=0.
        if count:
            # Rotate the second initial amplitude, thermal innovations and measurements by the same angle.
            omega=np.array([1.,np.exp(2j*np.pi*j/count)])
            t=init*omega[1]
            par['q'][:,1]=t.real;par['p'][:,1]=-t.imag
            out.append((low_path(par,w*omega,r,eps,solver)+obs*omega)*mult)
        else:out.append((low_path(par,w,r,eps,solver)+obs)*mult)
    return np.stack(out,axis=1)
def soft(z,a):return z/np.sqrt(z.real**2+z.imag**2+a*a)
def representation(X,m=2,kind='full'):
    # C-infinity functions of raw rectangular coordinates. No arg(), hard cuts or discontinuous unwrapping.
    a=soft(X,.085)
    u=a[:,:,1]*a[:,:,0].conj()**m
    center=soft(u@TRAP,.18)
    H=center**2
    h=u*center.conj()[:,None]
    p=a[:,1:]*a[:,:-1].conj()
    rel=p[:,:,1]*p[:,:,0].conj()**m
    rx=(X.real**2+X.imag**2)
    v=np.sqrt(rx+.007225)
    level=rx.mean(1)
    slopes=np.einsum('ntj,t->nj',rx,SLOPE)
    r=np.einsum('ntj,t->nj',v,SLOPE)
    s=slopes[:,0]-slopes[:,1]
    z=np.einsum('ntj,t->nj',p.imag,B)
    psi=rel.imag@B
    hat=h.imag@SLOPE
    diff=np.diff(v,axis=1)
    rough=(diff*diff).mean(1)+.0008
    log_r=np.log(rough)
    q=abs(center)**2
    common=[q,psi,hat,z,level,slopes,s,s*s,slopes*slopes,slopes[:,0]*slopes[:,1],
        r,slopes*psi[:,None],slopes*hat[:,None],s*psi,s*hat,z*s[:,None],
        psi**2,hat**2,z*z,psi*hat,z[:,0]*z[:,1],log_r,
        s*s*level[:,0],s*s/(.005+rough.sum(1)),slopes/np.sqrt(rough),s*s*q,
        (slopes[:,0]*slopes[:,1])*q,s*hat*q,s*psi*q]
    if kind=='full':
        common+=[v.reshape(len(X),-1),h.real,h.imag,p.imag.reshape(len(X),-1),rel.imag,
              (p.imag*p.imag).mean(1),np.log(.0004+(rel.imag**2).mean(1)),h.imag@CLOCK**2/143,
              np.log(.002+v.var(1)),slopes*level,z*slopes]
    elif kind=='slim':pass
    elif kind=='raw':
        common=[v.reshape(len(X),-1),h.real,h.imag,p.real.reshape(len(X),-1),p.imag.reshape(len(X),-1)]
    else:raise KeyError(kind)
    return H,np.column_stack(common)
def encode(X,m=2,kind='full'):
    n,r=X.shape[:2]
    H,f=representation(X.reshape(-1,12,2),m,kind)
    return H.reshape(n,r),f.reshape(n,r,-1)
def normalizer(seed,eps,kind='full',n=4096):
    h,f=encode(paths(n,seed,eps,lam=0.,law='raw'),kind=kind)
    return f.mean((0,1)),f.std((0,1))+1.e-8
def weights(law):
    if law.startswith('orbit'):
        n=int(law[5:])
        return np.full((2,n),1./n)
    return {k:np.array(v,dtype=float) for k,v in {
        'raw':[[1.],[1.]],'paired':[[.5,.5,0.],[.5,.5,-1.]],
        'anti':[[.5,.5],[.5,.5]],'difference':[[1.,0.],[1.,-1.]]
        }.items()}[law]
def design(h,law,c,stabilizer=.02):
    u,v=weights(law)
    quadratic=(abs(h)**2+stabilizer)*u
    target=np.stack([h.real,-h.imag],axis=-1)*(v/c)[None,:,None]
    return quadratic[:,:,None],target
def gradients(x,d,y,w):
    n=len(x)
    a=x.reshape(-1,x.shape[-1])
    out,b,h=sc.forward(a,w)
    delta=(out*d.reshape(-1,1)-y.reshape(-1,2))/n
    v=(delta@w[4].T)*(1.-h*h)
    u=(v@w[2].T)*(1.-b*b)
    return [a.T@u,u.sum(0),b.T@v,v.sum(0),h.T@delta,delta.sum(0)]
def fit(z,scale,law,c,seed,h=32,steps=600,rows=384,lr=.003):
    anchor,f=z
    x=(f-scale[0])/scale[1]
    n,r,p=x.shape
    assert rows%r==0
    d,y=design(anchor,law,c)
    g=np.random.default_rng(seed)
    w=sc.init(p,h,2,g)
    v=[np.zeros_like(a) for a in w];u=[q.copy() for q in v]
    for j in range(steps):
        ix=g.integers(0,n,size=rows//r)
        gs=gradients(x[ix],d[ix],y[ix],w)
        step=lr*(.03+.485*(1+np.cos(np.pi*j/steps)))
        for i,q in enumerate(gs):
            v[i]=.9*v[i]+.1*q
            u[i]=.999*u[i]+.001*q*q
            w[i]*=1-.01*step
            w[i]-=step*v[i]/(1-.9**(j+1))/(np.sqrt(u[i]/(1-.999**(j+1)))+1.e-8)
    assert all(np.isfinite(q).all() for q in w)
    return w
def ridge(z,scale,law,c=1.,reg=.03):
    anchor,f=z
    x=(f-scale[0])/scale[1]
    n,r,p=x.shape
    x=np.concatenate([np.ones((n*r,1)),x.reshape(-1,p)],axis=1)
    d,y=design(anchor,law,c)
    M=x.T@(d.reshape(-1,1)*x)/n
    b=x.T@y.reshape(-1,2)/n
    return np.linalg.solve(M+reg*np.eye(M.shape[0]),b)
def forward(HF,model,scale):
    h,f=HF
    x=(f-scale[0])/scale[1]
    if isinstance(model,list):v=sc.forward(x,model)[0]
    else:v=np.column_stack([np.ones(len(x)),x])@model
    return h*(v[:,0]+1j*v[:,1])
def derivative():
    g=np.random.default_rng(103000000)
    X=paths(80,103000100)
    a,f=encode(X)
    norm=normalizer(103000200,.06)
    x=(f-norm[0])/norm[1]
    w=sc.init(x.shape[-1],14,2,g)
    d,y=design(a,'paired',.06)
    gs=gradients(x,d,y,w)
    dirs=[]
    for j in range(10):
        D=[g.normal(size=w0.shape)*.1 for w0 in w]
        def score(t):
            zz=sc.forward(x.reshape(-1,x.shape[-1]),[m+t*v for m,v in zip(w,D)])[0]
            delta=zz.reshape(len(x),-1,2)
            return ((.5*d*delta-y)*delta).sum()/len(x)
        value=sum((k*v).sum() for k,v in zip(gs,D))
        estimate=(score(1.e-6)-score(-1.e-6))/2.e-6
        dirs.append(abs(value-estimate))
    e=np.exp(1j*g.normal(size=(len(X),1,2)))
    q=forward(representation(X[:,0]),w,norm)
    u=forward(representation(X[:,0]*e),w,norm)
    equiv=abs(q*(e[:,0,1]*e[:,0,0].conj()**2)**2-u).max()
    same=abs(X[:,0]-hs.world(len(X),103000100,on=True)[1]).max()
    assert max(dirs+[equiv,same])<1.e-7
    return dict(gradient=max(dirs),equivariance=equiv,common_path=same)
def convergence():
    g=np.random.default_rng(103020000)
    rows=[]
    eps=.06
    scale=normalizer(103010000,eps)
    for j,lam in enumerate((1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625)):
        z=paths(8192,103100000,eps,lam,'paired')
        a,f=encode(z)
        Z=(f-scale[0])/scale[1]
        F=(a[:,:,None]*np.concatenate([np.ones((*a.shape,1)),Z],axis=2)).real
        # Per path coefficient of a linear readout. Normalization is independent of this sample.
        obs=dict(raw=F[:,0],anti=(F[:,0]+F[:,1])*.5,difference=F[:,0]-F[:,2],paired=(F[:,0]+F[:,1])*.5-F[:,2])
        for method,Y in obs.items():
            cost={'raw':1,'anti':2,'difference':2,'paired':3}[method]
            vals=Y.var(0,ddof=1)
            rows.append(dict(lam=lam,method=method,paths=cost,n=len(Y),var=vals.sum(),
                        mean2=inner(Y.mean(0),Y.mean(0)),paid_var=cost*vals.sum()))
    for method,goal in [('raw',0),('anti',0),('difference',2),('paired',4)]:
        sel=[r for r in rows if r['method']==method][-4:]
        val=np.polyfit(np.log([r['lam'] for r in sel]),np.log([r['var'] for r in sel]),1)[0]
        print(method,round(val,5))
        assert abs(val-goal)<.12
    save('orientation_scale',rows)
if __name__=='__main__':
    check=derivative();print(check);record('orientation_check',check)
    convergence()
