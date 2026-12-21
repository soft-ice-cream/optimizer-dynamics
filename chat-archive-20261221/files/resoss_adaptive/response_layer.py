"""Variational learning of an observation response, without likelihood labels or linear solves at training.
The shape is (record, clock, period, feature). The first four output weights use the next increment.
"""
from projected_window import *
import micro_corrector as mc
from scipy.special import expit
P_RES=5
P=16
@lru_cache(None)
def templates(p=5):
    D=precompute(p)[0]
    F=mc.matrices()['F']
    H=np.einsum('rij,rjkl->ikl',D,F)/16
    A=D.mean(0)
    return H,A
def point_view(y,f,eps):
    # No 32-step products at inference.
    O=f['rot']
    u=mc.real(f['z'])
    H,A=templates()
    m=(u[:,:,:,None]*u[:,:,None,:]).reshape(len(u),u.shape[1],16)@H.reshape(-1,16).T
    r=f['r']
    drift=np.zeros_like(f['g']);drift[:,:,::2]=eps*(-GAM*r+.5*R/r)
    det=np.zeros_like(drift);det[:,:,3]=eps*r[:,:,1]
    d=-mat(tr(O),drift)@A.T
    v=mat(tr(O),det)@A.T
    d[:,:,8:]+=y@basis(P_RES)
    obs=f['d'].copy()
    alt=obs.copy()
    psi=np.angle(f['h'][:,1:]*f['h'][:,:-1].conj())
    alt[:,:,3]=.5*(r[:,1:,1]+r[:,:-1,1])*(2*f['t'][:,:,0]+psi)
    def local(s,x):
        w=mat(O,s[:,:,:4])[:,:-1]+mat(O,s[:,:,4:8])[:,1:]
        if x is not None:w=w+x
        return np.concatenate([np.pad(w,((0,0),(0,1),(0,0))),s[:,:,8:]],axis=-1)
    return local(d,obs),local(d,alt),local(m*eps,None),local(v,None)
def design_features(f,trial,j,eps):
    w,log,a,b=trial
    u=f['u'];n=len(u)
    r=f['r'];phase=f['h']
    W=weights(w,f)
    g=mc.real(f['z'])
    local=np.pad(w,((0,0),(0,1),(0,0)))
    delta=np.diff(local,axis=1,prepend=0.)
    gt=mat(tr(f['rot']),f['g'])
    const=np.column_stack([np.log(f['v']/eps),np.log(f['speed']),np.log1p(b),f['I']])
    T=u.shape[1]
    tags=np.zeros((n,T,4))
    tags[:,:,0]=float(j);tags[:,0,1]=1.;tags[:,-1,2]=1.;tags[:,:,3]=np.linspace(0.,11.,T)
    basic=np.concatenate([g,r,phase.real[...,None],phase.imag[...,None],gt,
                          local,delta,W[:,:,:4]-W[:,:,4:],W[:,:,:4]+W[:,:,4:],
                          np.broadcast_to(const[:,None],(n,T,const.shape[1])),tags],axis=-1)
    return basic
def fast_x(y,eps,training=True):
    f,ind,com=prep(y,eps)
    D,E,M,H=point_view(y,f,eps)
    Z=np.stack([design_features(f,u,j,eps) for j,u in enumerate((ind,com))],1)
    W=np.pad(np.stack([ind[0],com[0]],1),((0,0),(0,0),(0,1),(0,5)))
    B=np.stack([ind[3],com[3]],1)
    X=dict(X=Z,W=W,B=B,M=M,H=H,Y=np.stack([D,E],1),log=np.clip(com[1]-ind[1],-14.,14.))
    if training:
        q=[]
        for j in range(2):
            S=diffusion(f,eps,j,f['speed'])
            K=calculate(f,S,f['v'],eps,P_RES,R,True)
            O=f['rot']
            K[:,:,:4]=O@K[:,:,:4];K[:,:,4:8]=O@K[:,:,4:8]
            K[:,:,:,:4]=K[:,:,:,:4]@tr(O);K[:,:,:,4:8]=K[:,:,:,4:8]@tr(O)
            q.append(K)
        X['C']=np.stack(q,1)
    return X
def make_data(y,eps,training=True,bs=256):
    batches=[fast_x(y[i:i+bs],eps,training) for i in range(0,len(y),bs)]
    return {k:np.concatenate([z[k] for z in batches]) for k in batches[0]}
def expand(w):
    prev=np.pad(w[:,:,:-1,:4],((0,0),(0,0),(1,0),(0,0)))
    return np.concatenate([w[:,:,:,:4],prev,w[:,:,:,4:]],axis=3)
def quadratic(w,x):
    z=expand(w)
    return np.einsum('ntwi,ntwij,ntwj->nt',z,x['C'],z)+((1.3/np.sqrt(3.))*(w*x['H'][:,None]).sum((2,3)))**2
def product(x,w):
    a=(x['Y']*w).sum((2,3))
    b=(x['M'][:,None]*w).sum((2,3))
    return a,b
def assemble(a,b,log):
    return np.stack([np.column_stack([log*0.,a[:,0],b[:,0]]),
                     np.column_stack([log,a[:,1],b[:,1]])],1)
def eval_weights(w,x,scale='one'):
    a,b=product(x,w)
    if scale=='oracle':
        c=b/np.maximum(1.e-10,quadratic(w,x))
        return assemble(a*c,b*c,x['log'])
    if scale=='trial':
        v=(b+.005)/(x['B']+.005)
        return assemble(a/v,b/v,x['log'])
    return assemble(a,b,x['log'])
def dense_target(x):
    # Slow, independent oracle for small audit sets. No fitting uses this function.
    n,_,T,_=x['W'].shape
    left=4*(T-1);size=left+5*T
    q=np.zeros((n,2,size,size));z=np.zeros_like(x['W'])
    for t in range(T):
        h=[];v=[]
        if t<T-1:h+=list(range(4));v+=list(range(t*4,t*4+4))
        if t>0:h+=list(range(4,8));v+=list(range(t*4-4,t*4))
        h+=list(range(8,13));v+=list(range(left+5*t,left+5*(t+1)))
        i,j=np.ix_(v,v);a,b=np.ix_(h,h)
        q[:,:,i,j]+=x['C'][:,:,t,a,b]
    def unpack(r):return np.column_stack([r[:,:-1,:4].reshape(n,-1),r[:,:,4:].reshape(n,-1)])
    H=unpack(x['H'])
    q+=((1.3**2/3.)*H[:,:,None]*H[:,None,:])[:,None]
    rhs=unpack(x['M'])
    u=np.linalg.solve(q,rhs[:,None,:,None])[...,0]
    z[:,:,:-1,:4]=u[:,:,:left].reshape(n,2,T-1,4)
    z[:,:,:,4:]=u[:,:,left:].reshape(n,2,T,5)
    return z
def verify():
    e={}
    for eps in (.06,.015):
        y=sa.draw(24,948000000,eps,.5,'triple',view='raw')[:,0]
        x=fast_x(y,eps);z=dense_target(x)
        g=grid(y,fetch(y,eps),eps,p=5,physical=True)
        a,b=product(x,z);v=quadratic(z,x)
        err=max(abs(a-g[:,:,1]).max(),abs(b-g[:,:,2]).max(),abs(v-b).max())
        u=x['W']
        var=quadratic(u,x)
        rhs=product(x,u)[1]
        r=abs(2*rhs-var-(b-quadratic(z-u,x))).max()
        e[str(eps)]=dict(score=err,energy=r)
        assert max(err,r)<1.e-9
    record('response_layer_check',e);print(e)
if __name__=='__main__':verify()
