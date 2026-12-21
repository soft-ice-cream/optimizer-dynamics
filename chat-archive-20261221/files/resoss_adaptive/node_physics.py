"""Weak, near-1:1 oscillator networks. Exact finite-step empty-graph edge responses."""
from common import *
from functools import lru_cache
S=32
P=16
T=12
L=S*T
def parameters(batch,n,seed,eps=.06,stress=False,clock='independent',constant=False):
    if batch<1 or n<1 or eps<=0.:raise ValueError('Require positive system size and slow rate.')
    g=np.random.default_rng(seed)
    size=batch,n
    amp=np.sqrt(2*g.uniform(.45,1.85,size))
    phase=g.uniform(-np.pi,np.pi,size)
    force=g.uniform(.18,.75,size)*(1.4 if stress else 1.)
    gamma=g.uniform(.055,.22,size)
    delta=g.uniform(-1.3,1.3,size)*(2.5 if stress else 1.)
    speed=g.uniform(.5,1.75,size)*(1.18 if stress else 1.)
    sigma=g.uniform(.018,.16,size)
    if constant:
        gamma.fill(.1375);force.fill(.465);speed.fill(0.);delta.fill(0.);sigma.fill(.085)
    if clock=='common':speed[:]=speed[:,:1]
    elif clock!='independent':raise ValueError(clock)
    h=eps/S
    a=np.exp(-2.*gamma*h)
    b=np.sqrt(force*(-np.expm1(-4.*gamma*h)))
    return dict(q0=amp*np.cos(phase),p0=-amp*np.sin(phase),a=a,b=b,sigma=sigma,
                delta=delta,speed=speed,h=h,force=force,gamma=gamma,clock=clock)
def randoms(x,seed):
    m,n=x['a'].shape
    g=np.random.default_rng(seed)
    eta=g.standard_normal((L,m,n))
    c=g.standard_normal((L,m,n if x['clock']=='independent' else 1))
    theta=(2.*np.pi/S+x['h']*x['delta'])[None]+c*np.sqrt(x['h'])*x['speed'][None]
    e=g.standard_normal((m,n,T,P))
    return eta,theta,e
def edge_indices(n):return np.triu_indices(n,1)
def bernoulli(m,n,seed,prob=.5,signs=False):
    i,j=edge_indices(n)
    g=np.random.default_rng(seed)
    A=np.zeros((m,n,n))
    w=(g.random((m,len(i)))<prob).astype(float)
    if signs:w*=g.choice([-1.,1.],w.shape)
    A[:,i,j]=A[:,j,i]=w
    return A
def interaction(A,q):
    return np.einsum('bij,bj->bi',A,q)
def integrate(x,atoms,A=None,lam=0.,merged=False):
    """Keep pre-rotation displacement at every fine step. Last momentum is never observed."""
    a,b,h=x['a'],x['b'],x['h']
    m,n=a.shape
    eta,theta,noise=atoms
    q=x['q0'].copy();p=x['p0'].copy()
    coupled=(A is not None and lam!=0.)
    out=np.empty_like(eta)
    c=np.cos(theta);s=np.sin(theta)
    if coupled:
        kick=.5*h*lam*interaction(A,q)
    for t in range(L):
        out[t]=q
        if coupled:
            if merged:
                p=p-h*lam*(1. if t else .5)*interaction(A,q)
            else:p=p-kick
        p=a*p+b*eta[t]
        q,p=c[t]*q+s[t]*p,c[t]*p-s[t]*q
        if coupled and not merged:
            kick=.5*h*lam*interaction(A,q)
            p=p-kick
    ans=out.transpose(1,2,0)
    y=ans[...,::2].reshape(m,n,T,P)+np.sqrt(P)*x['sigma'][...,None,None]*noise
    if not np.isfinite(y).all():raise ArithmeticError('Nonfinite oscillator history.')
    return np.ascontiguousarray(y),np.ascontiguousarray(ans)
def label(x,eta):
    c=-(x['h']*x['a']/x['b'])
    u=c[...,None]*eta.transpose(1,2,0)
    u[...,0]*=.5
    # Innovations at or after the last displacement sample have conditional mean zero exactly.
    u[...,-2:]=0.
    return np.ascontiguousarray(u)
def empty(m,s,eps=.06,stress=False,constant=False,smoothed=False):
    x=parameters(m,1,s,eps,stress,constant=constant)
    atoms=randoms(x,s+1)
    y,q=integrate(x,atoms)
    out=dict(y=y[:,0],m=q[:,0],u=label(x,atoms[0])[:,0])
    if smoothed:
        import node_smoother
        a=atoms[1][:,:,0].T
        b=[x[k][:,0] for k in ('q0','p0','a','b','sigma')]
        mhat,uhat=node_smoother.smooth(y[:,0],a,*b,x['h'])
        out.update(sm=mhat,su=uhat)
    return out
def singletons(m,s,eps=.06,stress=False,constant=False,smoothed=False,batch=512):
    out=[empty(min(batch,m-i),s+10*(i//batch),eps,stress,constant,smoothed) for i in range(0,m,batch)]
    return {k:np.concatenate([d[k] for d in out]) for k in out[0]}
def draw(m,n,seed,eps,lam,stress=False,prob=.5,clock='independent',constant=False,signs=False,law='ordinary'):
    x=parameters(m,n,seed,eps,stress,clock,constant)
    atoms=randoms(x,seed+1)
    A=bernoulli(m,n,seed+2,prob,signs)
    y=integrate(x,atoms,A,lam)[0]
    i,j=edge_indices(n)
    if law=='ordinary':return y,A[:,i,j]
    if law=='complement':
        if prob!=.5 or signs:raise ValueError('A complement preserves a binary graph at p=1/2 only.')
        B=1.-np.eye(n)[None]-A
        other=integrate(x,atoms,B,lam)[0]
        return np.stack([y,other],1),np.stack([A[:,i,j],B[:,i,j]],1)
    if law=='null':
        other=integrate(x,atoms)[0]
        return np.stack([y,other],1),A[:,i,j]
    raise ValueError(law)
def simulate(m,n,s,eps=.06,lam=.5,batch=256,**kw):
    d=[draw(min(batch,m-i),n,s+10*(i//batch),eps,lam,**kw) for i in range(0,m,batch)]
    return np.concatenate([x for x,y in d]),np.concatenate([y for x,y in d])
def tangent(x,atoms,A,q_free):
    """Derivative at zero coupling in the exact fine-step simulator."""
    a=x['a'];h=x['h'];theta=atoms[1]
    q=np.zeros_like(a);p=np.zeros_like(a)
    ans=np.empty_like(q_free)
    for t in range(L):
        ans[...,t]=q
        p=a*(p-h*(1. if t else .5)*interaction(A,q_free[...,t]))
        c=np.cos(theta[t]);s=np.sin(theta[t])
        q,p=c*q+s*p,c*p-s*q
    return ans
def score_terms(x,atoms,A,q):
    # Required shift to simulate a coupled path under the free dynamics.
    a,b,h=x['a'],x['b'],x['h']
    v=-(h*a/b)[...,None]*np.einsum('bnm,bmt->bnt',A,q)
    v[:,:,0]*=.5;v[:,:,-2:]=0.
    h=np.sum(v*atoms[0].transpose(1,2,0),axis=(1,2))
    d=np.sum(v*v,axis=(1,2))
    return v,h,d
def edge_score(m,u):
    p=u@m.swapaxes(-1,-2)
    i,j=edge_indices(m.shape[-2])
    return p[...,i,j]+p[...,j,i]
def verify():
    n=5;b=24;s=1140000000;eps=.06;lam=.5
    x=parameters(b,n,s,eps);r=randoms(x,s+1)
    A=bernoulli(b,n,s+2)
    y,q=integrate(x,r,A,lam)
    z,w=integrate(x,r,A,lam,True)
    err={'merged':abs(q-w).max()}
    v,h,d=score_terms(x,r,A,q)
    new=r[0]+lam*v.transpose(2,0,1)
    u,O=integrate(x,(new,r[1],r[2]))
    err['replay']=abs(y-u).max()
    err['likelihood']=abs(.5*((new**2-r[0]**2).sum((0,2)))-lam*h-.5*lam**2*d).max()
    x0,q0=integrate(x,r)
    v,h,d=score_terms(x,r,A,q0)
    i,j=edge_indices(n)
    e=edge_score(q0,label(x,r[0]))
    err['pair_score']=abs(h-(e*A[:,i,j]).sum(-1)).max()
    h0=1.e-4
    t=tangent(x,r,A,q0)
    fd=(integrate(x,r,A,h0)[1]-integrate(x,r,A,-h0)[1])/(2*h0)
    err['tangent']=abs(fd-t).max()
    # In a free oscillator the variation is linear in the prescribed momentum shift.
    v[:,:,-2:]=-(x['h']*x['a']/x['b'])[...,None]*np.einsum('bnm,bmt->bnt',A,q0[:,:,-2:])
    dq=integrate(x,(r[0]+v.transpose(2,0,1),r[1],r[2]))[1]-q0
    err['response']=abs(dq-t).max()
    # Period projection of the micro force recovers the rotating-frame resonant coupling.
    z=(x['q0']-1j*x['p0'])/np.sqrt(2.)
    v=np.exp(2j*np.pi*np.arange(S)/S)
    clean=np.sqrt(2.)*(z[...,None]*v).real
    f=1j/np.sqrt(2.)*np.einsum('bnm,bmt->bnt',A,clean)*v.conj()
    err['average_force']=abs(f.mean(-1)-.5j*interaction(A,z)).max()
    print(err)
    assert max(err.values())<5.e-8
    record('node_physics_check',err)
if __name__=='__main__':verify()
