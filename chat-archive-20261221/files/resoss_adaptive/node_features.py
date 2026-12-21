"""Per-node covariant estimates of the two adjoint factors. Only observations enter at inference."""
from node_physics import *
from scipy.special import expit
GAM=.1375
RH=GAM*.465
def basis(k):
    return np.exp(-2j*np.pi*np.arange(k)/k)*np.sqrt(2.)/k
def decompose(d,cond=False):
    """The carrier product is exactly the orthogonal projection of the micro score."""
    m=d['sm' if cond else 'm'].reshape(-1,T,S)@basis(S)
    u=d['su' if cond else 'u'].reshape(-1,T,S)@(S*basis(S))
    return m,u
def sym(m,u):
    # m and u are [graph, node, time] and complex, in the same rotating coordinate.
    a=(u@m.conj().swapaxes(-1,-2)).real
    i,j=edge_indices(m.shape[1])
    return a[:,i,j]+a[:,j,i]
def estimate(y,eps):
    """Rough noise and clock estimates. Form the analytical instantaneous filter."""
    z=y@basis(P)
    r=np.maximum(.15,abs(z))
    v=z/np.maximum(abs(z),1.e-12)
    if np.min(abs(z))<1.e-12:
        if not np.all(abs(y)==1.):raise ValueError('Zero carrier magnitude in a cycle.')
        # Quantization gives a positive probability of exact DFT cancellation. Use an odd local reference.
        bad=abs(z)<1.e-12
        v[bad]=y[:,:,0][bad]
        z[bad]=0.
    W=2*np.pi/P
    c=2*np.cos(W)
    h=y.reshape(len(y),-1)
    d=h[:,2:]+h[:,:-2]-c*h[:,1:-1]
    var=(d*d).mean(1)/((2+c*c)*P)
    a=np.angle(z[:,1:]*z[:,:-1].conj())
    if np.all(abs(y)==1.):
        # Pin the representative of an exact half-turn independently of signed zero.
        h=v[:,1:]*v[:,:-1].conj()
        a=np.where((h.real<0.)&(np.abs(h.imag)<1.e-12),np.pi,np.angle(h))
    rm=.5*(r[:,:-1]+r[:,1:])
    vr=var
    I=(r**2).mean(1)
    for _ in range(3):
        speed=np.clip(.2*1.125**2+.8*1.5*((a*a).mean(1)-(RH*eps+2*vr)/I)/eps,.5**2,1.75**2)
        vr=np.clip(var-2.*eps*(2*RH+I*speed)/(P*P*(2+c*c)),.018**2,.16**2)
    delta=np.diff(r,axis=1)+eps*(GAM*rm-.5*RH/rm)
    ang=a*rm
    H=np.eye(T-1)
    L=2*H-np.eye(T-1,k=1)-np.eye(T-1,k=-1)
    Q=RH*eps*H+vr[:,None,None]*L
    QT=Q+eps*speed[:,None,None]*rm[:,None,:]**2*H
    QT+=((eps*1.3)**2/3.)*rm[:,None,:]*rm[:,:,None]
    # Uniform drift approximated by a Gaussian prior with the same variance.
    l=np.linalg.solve(Q,delta[...,None])[...,0]
    b=np.linalg.solve(QT,ang[...,None])[...,0]
    w=-.5j*eps*(l+1j*b)*v[:,:-1]*np.exp(.5j*a)
    u=np.zeros_like(z)
    u[:,1:]+=.5*w;u[:,:-1]+=.5*w
    return dict(z=z,r=r,v=v,a=a,delta=delta,ang=ang,vr=vr,speed=speed,w=w,u=u,Q=Q,QT=QT)
def pad(q,left=True):
    extra=[(0,0),(1,0) if left else (0,1)]+[(0,0)]*(q.ndim-2)
    return np.pad(q,extra)
def real(z):return np.stack([z.real,z.imag],-1)
def compl(z):return z[...,0]+1j*z[...,1]
def block(y,eps=.06):
    a=estimate(y,eps)
    z,u,r,v,w,delta,ang=(a[k] for k in ['z','u','r','v','w','delta','ang'])
    tags=np.zeros((*r.shape,3))
    tags[:,0,0]=1.;tags[:,-1,1]=1.;tags[:,:,2]=np.linspace(-1,1,T)
    static=np.column_stack([np.log(a['vr']/eps),np.log(a['speed']),np.log(eps)*np.ones(len(r)),
                 np.mean(r,1),np.std(r,1),(a['a']**2).mean(1),np.mean(ang,1)])
    ctx=np.broadcast_to(static[:,None,:],(*r.shape,static.shape[-1]))
    w0=pad(w)*v.conj();w1=pad(w,False)*v.conj()
    k=np.sqrt(eps/.06)
    dyn=np.stack([r,1./r,pad(delta)/k,pad(delta,False)/k,pad(ang)/k,pad(ang,False)/k,
                 w0.real/k,w0.imag/k,w1.real/k,w1.imag/k],-1)
    # Uniform rotations preserve the slow part. Each micro feature below is even under a whole-node sign flip.
    carrier=np.sqrt(2.)*(z[...,None]*np.exp(2j*np.pi*np.arange(P)/P)).real
    spill=(y-carrier)/np.sqrt(a['vr'][:,None,None]*P+eps*.3)
    extra=np.concatenate([real(v**2),spill*v.real[...,None],spill*v.imag[...,None]],axis=-1)
    base=np.concatenate([real((z*v.conj()).astype(complex)),real((u*v.conj())/k)],-1)
    info=np.concatenate([tags,ctx,dyn],-1)
    return dict(info=info,extra=extra,base=base,v=v,z=z,u=u,coef=np.full(len(v),k))
def blocks(y,eps=.06,batch=512):
    if not (y.ndim==3 and y.shape[1:]==(T,P) and np.isrealobj(y) and np.isfinite(y).all() and eps>0):
        raise ValueError('Expected finite scalar records [count,12,16] and positive epsilon.')
    data=[block(y[i:i+batch],eps) for i in range(0,len(y),batch)]
    return {k:np.concatenate([q[k] for q in data]) for k in data[0]}
def assemble(x,kind='full'):
    if kind=='slow':return x['info']
    if kind=='full':return np.concatenate([x['info'],x['extra']],-1)
    if kind=='angle':return x['info'][...,:-4]
    if kind=='raw':return np.concatenate([x['info'][...,:3],x['extra'],x['info'][...,10:11]],-1)
    raise ValueError(kind)
def labels(x,d,cond):
    m,u=decompose(d,cond)
    v=x['v'].conj()
    return np.concatenate([real(m*v),real((u*v)/x['coef'][:,None])],axis=-1)
def restore(x,w):
    return compl(w[...,:2])*x['v'],compl(w[...,2:])*x['v']*x['coef'][:,None]
def flat(x,axis):
    return x.reshape(-1,axis,x.shape[-1])
def compute(x,n):
    return sym(flat(x[0],n),flat(x[1],n))
def linear_fit(y,d,cond,ridge=.01):
    """Full linear regression for both score factors, without interactions or phase alignment."""
    X=y.reshape(len(y),-1)
    m=d['sm' if cond else 'm'];u=d['su' if cond else 'u']
    Y=np.concatenate([m,u],axis=1)
    return np.linalg.solve(X.T@X+len(y)*ridge*np.eye(X.shape[1]),X.T@Y)
def linear_score(y,W,n):
    r=y.reshape(len(y),-1)@W
    m,u=np.split(r,2,axis=-1)
    return edge_score(flat(m,n),flat(u,n))
def encode(x,kind,mu=None,sd=None):
    a=assemble(x,kind)
    if mu is None:
        mu=a.mean((0,1));sigma=a.std((0,1))
        # A constant training column has no learned coefficient. Ignore it also outside the fit range.
        sd=np.where(sigma<1.e-9,0.,sigma+.001)
    return np.divide(a-mu,sd,out=np.zeros_like(a),where=sd>0.),mu,sd
def both(y):
    return np.concatenate([pad(y[:,:-1]),y,pad(y[:,1:],False)],-1)
def infer(x,model):
    h,_,_=encode(x,str(model['kind']),model['mu'],model['sd'])
    def lin(z,i):
        return z@model[f'w{i}'].T+model[f'b{i}']
    def act(z):return z*expit(z)
    h=act(lin(h,0))
    for j in range(1,int(model['depth'])+1):
        h=h+act(lin(both(h),j))
    y=lin(h,int(model['depth'])+1)*model['scale']
    if int(model['skip']):y+=x['base']
    return restore(x,y)
def verify():
    m=128
    d=singletons(m,1141000000,smoothed=True)
    f=blocks(d['y'])
    g=blocks(-d['y'])
    err={}
    for name in ('info','extra','base'):err['sign_'+name]=abs(f[name]-g[name]).max()
    for cond in (False,True):
        p,q=restore(f,labels(f,d,cond));r,t=decompose(d,cond)
        err['inverse'+str(cond)]=max(abs(p-r).max(),abs(q-t).max())
    y=d['sm'];u=d['su'];K=8
    phi=basis(S)
    C=np.stack([phi.real,phi.imag],1)*np.sqrt(S)
    Q=C@C.T
    err['proj']=abs(Q@Q-Q).max()
    pm=(y.reshape(-1,T,S)@Q).reshape(m,-1)
    pu=(u.reshape(-1,T,S)@Q).reshape(m,-1)
    base=edge_score(flat(pm,K),flat(pu,K))
    full=edge_score(flat(y,K),flat(u,K))
    err['energy']=abs(compute(decompose(d,True),K)-base).max()
    err['orthogonal']=abs(full-base-edge_score(flat(y-pm,K),flat(u-pu,K))).max()
    err['tail']=abs(u[:,-2:]).max()
    assert max(err.values())<1.e-8
    record('node_features_check',err);print(err)
if __name__=='__main__':verify()
