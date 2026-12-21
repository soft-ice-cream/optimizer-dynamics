"""Colored phase regression in a single calibrated nonlinear oscillator."""
from crossdyn_spec import *
import crossdyn_analytic as ca
H=TAU/K
ENV=('ou','sine')
COUNT=16
TRAIN=1024
EVAL=4096
CHART=ROOT/'crossdyn_cache'
SAVED=ROOT/'crossdyn_colored_models'
def basis(env):
    t=np.arange(K)+.5
    if env=='ou':
        return SIGMA_DET*np.linalg.cholesky(np.exp(-H*abs(t[:,None]-t[None,:])/.30))
    if env=='sine':
        phase=t*(2.*np.pi/K)
        return SIGMA_DET*np.column_stack([np.cos(phase),np.sin(phase)])
    if env=='static':return np.full((K,1),SIGMA_DET)
    raise ValueError(env)
def field(m,u,G):
    """p=(M^{-1}+eps*G G^T)^{-1} u with a symmetric solve, valid for zero mass."""
    x=np.sqrt(m)
    gram=G@G.T
    A=np.eye(m.shape[1])+H*(x[:,:,None]*x[:,None,:])*gram
    return x*np.linalg.solve(A,(x*u)[...,None])[...,0]
def stat(data):
    return tuple(data[j] for j in (0,1,2,3,5,6))
def geometry(y,data,G):
    q,p,F,gam,nu,sig=stat(data)
    rho=np.exp(-np.arccosh(1.+H*(2.*F*gam+nu**2*(q*q+p*p)/2.)/(4.*sig*sig)))
    j=np.arange(K)
    weights=rho[:,None,None]**abs(j[:,None]-j[None,:])
    z=(weights@y[...,None])[...,0]/weights.sum(-1)
    r2=abs(z)**2
    u=gain(r2)
    m=r2/((F*gam)[:,None]+nu[:,None]**2*r2)
    p1=field(m,u,G)
    Q=np.eye(K)+(H/nu**2)[:,None,None]*(G@G.T)
    v1=np.sqrt(H)*nu[:,None]*(m*u)
    v2=np.sqrt(H)*nu[:,None]*(Q@p1[...,None])[...,0]
    dirs=np.stack([v1,v2],axis=-1)
    return dirs,Q
def actual(data,det,G):
    q,p,F,gam,d,nu,sig,xi,c,eta=data
    # One constant frequency increment within each observed period.
    e=c+np.sqrt(H/S)*(det@G.T)[:,:,None]/nu[:,None,None]
    return q,p,F,gam,d,nu,sig,xi,e,eta
def labels(data,det,t,G):
    import crossdyn as phy
    a=actual(data,det,G)
    y,tr,peak=phy.simulate(a,t,'duffing',sd=0.,track=True)
    dirs,Q=geometry(y,data,G)
    z=a[8].sum(-1)/np.sqrt(S)
    c=data[8].sum(-1)/np.sqrt(S)
    projected=np.linalg.solve(Q,dirs)
    v=phy._all(*a[:9],t,TAU,0.,C,y,tr,dirs/np.sqrt(S))
    d=dict(zip(phy.COLS,v.T))
    base=d['force']
    dyn=base-d['ell']-t*d['change']
    joint=base-d['ell_joint']-t*d['change_joint']
    dot=lambda x,y:np.einsum('bk,bk->b',x,y)
    out=dict(path=d['path'],force=base,dynamic=dyn+dot(c,dirs[...,0]),
             reduced=dyn+dot(z,projected[...,0]),joint=joint+dot(z,projected[...,1]),
             predicted=dot(dirs[...,0],dirs[...,0]-projected[...,0]))
    return y,out,peak
def readout(y,G,teacher=None):
    x=ca.working(y,'duffing',teacher=teacher)
    n=len(y)
    if teacher is None:
        sig2=x[:,7];nu2=x[:,8]
        heat=np.full(n,.12*.45)
        M=.5*(G[1:]+G[:-1])
        h=np.full(K-1,H)
        ext=y
    else:
        q,p,F,gam,nu,sig=teacher
        sig2=sig**2;nu2=nu**2
        heat=F*gam
        M=np.vstack([G[:1],.5*(G[1:]+G[:-1])])
        h=np.full(K,H);h[0]*=.5
        ext=np.column_stack([(q-1j*p)/np.sqrt(2.),y])
    r=abs(ext)
    mid=np.maximum(.15,.5*(r[:,:-1]+r[:,1:]))
    ang=np.angle(ext[:,1:]*ext[:,:-1].conj())
    k=mid.shape[1]
    L=np.eye(k,k=1)+np.eye(k,k=-1)
    W=2.*np.eye(k)/3.+L/6.;V=2.*np.eye(k)-L
    if teacher is not None:W[0,0]=1./3.;V[0,0]=1.
    outer=lambda a:a[:,:,None]*a[:,None,:]
    Q=H*heat[:,None,None]*W+sig2[:,None,None]*V
    Q+=H*nu2[:,None,None]*outer(mid)*W+outer(h*mid)*(M@M.T)
    u=gain(mid**2)
    f=h*mid*u
    z=np.linalg.solve(Q,f[...,None])[...,0]
    score=(z*mid*ang).sum(-1)
    info=(z*f).sum(-1)
    x[:,0]=score;x[:,1]=info
    if teacher is None:x[:,4]=score;x[:,5]=info
    else:
        mass=mid**2/(heat[:,None]+nu2[:,None]*mid**2)
        v=field(h*mass/H,u,M)
        x[:,2]=H*(u*v).sum(-1)
    return x
def build(env,start,n,supervise):
    import crossdyn as phy
    G=basis(env)
    items=[]
    for j in range(0,n,256):
        seed=start+j//256
        d=draws(256,seed)
        z=np.random.default_rng(seed+1000).normal(size=256)
        t,jac=coupling(z,AMP)
        det=np.random.default_rng(seed+2000).normal(size=(256,G.shape[1]))
        rec=dict(z=z,theta=t,jac=jac)
        if supervise:
            y,ell,peak=labels(d,det,t,G)
            rec.update({k:v*jac for k,v in ell.items() if k!='predicted'})
            rec.update(predicted=ell['predicted'],conditioning=readout(y,G,stat(d)))
        else:
            y,_,peak=phy.simulate(actual(d,det,G),t,'duffing',sd=0.)
        rec.update(features=readout(y,G),peak=peak)
        items.append(rec)
    return {k:np.concatenate([item[k] for item in items])for k in items[0]}

def check():
    import crossdyn as phy
    from crossdyn_check import functional
    rows=[]
    for i in range(4):
        d=draws(128,1840000000+i)
        t=np.random.default_rng(1840001000+i).uniform(-1.,1.,128)
        y,ell,_=phy.labels(d,t,'duffing')
        G=basis('static')
        u,v,_=labels(d,d[4][:,None],t,G)
        a=readout(u,G);b=ca.working(u,'duffing')
        c=readout(u,G,stat(d));e=ca.working(u,'duffing',teacher=stat(d))
        row=dict(batch=i,y=abs(y-u).max(),student=abs(a-b).max(),teacher=abs(c-e).max(),
                 **{k:abs(v[k]-ell[k]).max()for k in ('path','force','dynamic','reduced','joint')})
        assert max(list(row.values())[1:])<1.e-8
        rows.append(row)
    save('crossdyn_colored_static',rows)
    weak=[]
    for i,env in enumerate(ENV):
        G=basis(env)
        bag=[]
        for j in range(32):
            seed=1840100000+i*100000+j
            d=draws(256,seed)
            t=np.random.default_rng(seed+1000).uniform(-1.,1.,256)
            det=np.random.default_rng(seed+2000).normal(size=(256,G.shape[1]))
            y,ell,_=labels(d,det,t,G)
            a=actual(d,det,G)
            f=lambda t:functional(phy.simulate(a,t,'duffing',sd=0.)[0])
            h=1.e-5
            der=(f(t+h)-f(t-h))/(2.*h)
            mat=np.column_stack([ell[k] for k in ('dynamic','reduced','joint')])
            bag.append(functional(y)[:,None,:]*mat[:,:,None]-der[:,None,:])
        values=np.concatenate(bag)
        for j,key in enumerate(('dynamic','reduced','joint')):
            for r in range(4):
                a=values[:,j,r]
                se=np.std(a,ddof=1)/np.sqrt(len(a))
                weak.append(dict(env=env,key=key,observable=r,n=len(a),error=a.mean(),se=se,z=a.mean()/se))
    save('crossdyn_colored_weak',weak)
    z=max(abs(r['z']) for r in weak)
    print('max weak residual z',z,flush=True)
    if z>5.:raise ArithmeticError('Check joint score')
def seed(env,u):return 1841000000+3000000*ENV.index(env)+100000*u
def file(env,u,folder=CHART):return folder/f'colored_{env}_{u:02d}.npz'
def cases():return [(env,u) for u in range(COUNT) for env in ENV]
def run():
    check()
    for env,u in cases():
        path=file(env,u)
        if path.exists():continue
        s=seed(env,u)
        tr=build(env,s,TRAIN,True);ev=build(env,s+20000,EVAL,False)
        dump(path,dict(env=env,u=u,seed=s,train=tr,test=ev))
        print(env,u,flush=True)
if __name__=='__main__':run()
