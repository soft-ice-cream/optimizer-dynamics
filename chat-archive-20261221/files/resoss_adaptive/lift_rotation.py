"""Rotate two orthogonal projections of 32 real momentum kicks, retaining their exact marginal law."""
from orientation import *
def plane(p,U,eps):
    """For fixed external rotations, M maps one frame's real kicks to both final coordinates at kappa=0."""
    f,s,n=U.shape[:3]
    assert s==32
    beta=p['clock']*2*np.sqrt(eps/s)
    phi=4*np.pi/s+eps/s*p['delta']+beta*U[:,:,:,3]
    c=np.cos(phi);z=np.sin(phi)
    d=np.exp(-2*eps/s*p['gamma'][:,1])
    M=np.empty((f,n,2,s))
    xx=np.ones((f,n));yy=xx.copy()
    xy=np.zeros((f,n));yx=xy.copy()
    for k in range(s-1,-1,-1):
        a,b=c[:,k],z[:,k]
        P=a*xy-b*xx;Q=a*yy-b*yx
        M[:,:,0,k]=-P;M[:,:,1,k]=-Q
        xx,xy=xx*a+xy*b,d*P
        yx,yy=yx*a+yy*b,d*Q
    # Symmetric row whitening via a 2x2 SPD square root.
    G=M@M.swapaxes(-1,-2)
    det=np.sqrt(np.linalg.det(G))
    T=G+det[...,None,None]*np.eye(2)
    T/=np.sqrt(G[:,:,0,0]+G[:,:,1,1]+2*det)[...,None,None]
    C=np.linalg.solve(T,M)
    assert np.max(abs(C@C.swapaxes(-1,-2)-np.eye(2)))<1.e-10
    return M,C
def draw_u(p,seed,frames=11):
    n=len(p['q'])
    U=np.random.default_rng(seed+1).normal(size=(frames,32,n,4))
    U[:,:,p['shared'],3]=U[:,:,p['shared'],2]
    return U
def spin(U,C,v):
    W=U.copy()
    x=U[:,:,:,1].swapaxes(1,2)
    B=np.array([[v.real-1,-v.imag],[v.imag,v.real-1]])
    e=np.einsum('fnij,fnj->fni',C,x)
    y=np.einsum('fnij,fni->fnj',C,e@B.T)
    W[:,:,:,1]+=y.swapaxes(1,2)
    return W
def carousel(n,seed,L=5,eps=.06,lam=1.,rotate_noise=True):
    p=params(n,seed,False)
    p['nonlinear'][:]=True
    p['kappa']=np.random.default_rng(seed+8).uniform(.28,.96,n)*np.random.default_rng(seed+9).choice([-1.,1.],n)*lam
    U=draw_u(p,seed)
    if L>1 and rotate_noise:_,C=plane(p,U,eps)
    obs=noise(p,seed+2,12)
    init=p['q'][:,1]-1j*p['p'][:,1]
    Y=[]
    for j in range(L):
        v=np.exp(2j*np.pi*j/L)
        W=U if j==0 or not rotate_noise else spin(U,C,v)
        p['q'][:,1]=(init*v).real;p['p'][:,1]=-(init*v).imag
        x=levels.gen.simulate(p,levels.Replay(W.reshape(-1,n,4)),eps=eps,frames=12)
        Y.append(x+obs*np.array([1.,v]))
    return np.stack(Y,1)
def check():
    n=128;eps=.06;seed=228000000
    y=carousel(n,seed)
    p=params(n,seed,False)
    p['nonlinear'][:]=True
    p['kappa']=np.random.default_rng(seed+8).uniform(.28,.96,n)*np.random.default_rng(seed+9).choice([-1.,1.],n)
    ref=levels.gen.simulate(p,seed+1,eps=eps,frames=12)+noise(p,seed+2,12)
    match=abs(ref-y[:,0]).max()
    p['kappa'][:]=0.
    p['q'][:]=0.;p['p'][:]=0.
    U=draw_u(p,seed,1)
    M,C=plane(p,U,eps)
    Z=levels.gen.simulate(p,levels.Replay(U.reshape(-1,n,4)),eps=eps,frames=2)
    m=np.einsum('nij,jn->ni',M[0],U[0,:,:,1])
    a=np.sqrt(p['force'][:,1]*(-np.expm1(-4*eps/32*p['gamma'][:,1]))/2)
    direct=abs(Z[:,1,1]-a*(m[:,0]+1j*m[:,1])).max()
    v=np.exp(.643j)
    H=np.array([[v.real,-v.imag],[v.imag,v.real]])
    P=np.eye(32)+C.swapaxes(-1,-2)@(H-np.eye(2))@C
    orth=abs(P@P.swapaxes(-1,-2)-np.eye(32)).max()
    exact=abs(C@P-H@C).max()
    W=spin(U,C,v)
    actual=abs(np.einsum('nij,jn->ni',P[0],U[0,:,:,1])-W[0,:,:,1].T).max()
    errs=dict(marginal=match,end_response=direct,orthogonal=orth,plane=exact,rotation=actual)
    assert max(errs.values())<1.e-10,errs
    print(errs);record('rotation_lift_check',errs)
if __name__=='__main__':check()
