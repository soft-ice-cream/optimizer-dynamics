"""Condition the carrier increments on discarded scalar Fourier bins, by Schur complements."""
from window_metric import *
from functools import lru_cache
@lru_cache(None)
def basis(p=5):
    # Orthonormal real complement of cos/sin at the two carrier harmonics.
    z=np.exp(2j*np.pi*np.arange(P)[:,None]*np.arange(3,P//2)/P)
    mat=np.column_stack([np.ones(P),*[u for v in z.T for u in (v.real,v.imag)],(-1.)**np.arange(P)])
    N=mat/np.sqrt((mat**2).sum(0))
    assert 0<p<=P-4
    return N[:,:p]
@lru_cache(None)
def precompute(p=5):
    N=basis(p)
    F=-np.cumsum(np.sqrt(2.)*N[:,:,None]*C[:,None,:],axis=0)
    D=np.concatenate([PRE,J-PRE,F],axis=1)
    L=8+p
    maps=np.einsum('rij,rkl->ikjl',D,D).reshape(L*L,16)/P
    # Additive velocity noise from the original fine step, integrated in the rotating frame.
    # Each observed increment contains two momentum updates at the left and middle angle.
    arg=np.arange(P*2)[:,None]*OMEGA/2
    phase=np.exp(-1j*arg)*(-1j)
    v=np.zeros((P*2,4,2))
    v[:,::2,:]=phase.real[:,None,:]*np.eye(2)
    v[:,1::2,:]=phase.imag[:,None,:]*np.eye(2)
    V=2*(v@tr(v)).reshape(P,2,4,4).mean(1)
    heat=np.einsum('rij,rjk,rlk->il',D,V,D)/P
    E=np.zeros((L,L))
    E[:4,:4]=E[4:8,4:8]=J
    E[:4,4:8]=E[4:8,:4]=-J
    E[8:,8:]=P*np.eye(p)
    return D,maps,heat,E
def force(z):
    # Per-step force includes the left half kick, the entire middle kick, and the right half kick.
    arg=np.exp(1j*np.arange(2*P+1)[:,None]*OMEGA/2)
    q=np.sqrt(2.)*(z[:,:,None,:]*arg).real
    a,b=q[...,0],q[...,1]
    R=1j*arg.conj()*np.stack([2*a*b,a*a],-1)/np.sqrt(2.)
    U=(R[:,:,:-1:2]+2*R[:,:,1::2]+R[:,:,2::2])*.25
    return np.stack([U.real,U.imag],-1).reshape(*z.shape[:2],P,4)
def expectations(y,f,eps,p,physical=False):
    D=precompute(p)[0]
    O=f['rot']
    r=f['r']
    # Local radial-tangential free drift, resonant field and detuning response.
    drift=np.zeros_like(f['g']);drift[:,:,::2]=eps*(-GAM*r+.5*R/r)
    det=np.zeros_like(drift);det[:,:,3]=r[:,:,1]
    m=np.stack([drift,f['g'],det],-1)
    v=(D.mean(0)@tr(O))@m
    if physical:
        v[:,:,:,1]=np.einsum('rij,ntrj->nti',D,force(f['z']))/P
    v[:,:,:4]=O@v[:,:,:4]
    v[:,:,4:8]=O@v[:,:,4:8]
    Y=f['d']
    alt=Y.copy()
    alt[:,:,3]=.5*(r[:,1:,1]+r[:,:-1,1])*(2*f['t'][:,:,0]+np.angle(f['h'][:,1:]*f['h'][:,:-1].conj()))
    # For conditional regression the residual vector is [observation - drift, signed response, detuning].
    v[:,:,:,0]*=-1
    v[:,:,8:,0]+=y@basis(p)
    return v,Y,alt
def calculate(f,S,v,eps,p,thermal=R,physical=False):
    D,W,U,E=precompute(p)
    O=f['rot'];n=len(O)
    M=tr(O)@S@O
    if physical:
        M-=eps*thermal*J
    A=(M.reshape(-1,16)@W.T).reshape(n,M.shape[1],8+p,8+p)
    A+=v[:,None,None,None]*E
    if physical:A+=eps*thermal*U
    return A
def condition(f,cov,signals,shared):
    v,Y,alt=signals
    R=cov[:,:,8:,8:]
    s,log=np.linalg.slogdet(R)
    assert np.all(s==1)
    inv=np.linalg.inv(R)
    H=cov[:,:,:8,8:]
    K=H@inv
    S=cov[:,:,:8,:8]-K@tr(H)
    O=f['rot']
    L=O@S[:,:,:4,:4]@tr(O)
    B=O@S[:,:,4:,4:]@tr(O)
    U=O@S[:,:,4:,:4]@tr(O)
    e=v[:,:,8:]
    q=K@e
    M=v[:,:-1,:4]+v[:,1:,4:8]-(O[:,:-1]@q[:,:-1,:4]+O[:,1:]@q[:,1:,4:])
    M[...,0]+=alt if shared else Y
    G,d=block(L[:,:-1]+B[:,1:],U[:,1:-1],M)
    A=np.sum(tr(e)@inv@e,axis=1)
    return G+A,d+log.sum(1)
def convert(G,d,eps,detune=1.3):
    k=(eps*detune)**2/3.
    L=1.+k*G[:,2,2]
    H=G[:,:2,:2]-G[:,:2,2,None]*G[:,None,2,:2]*(k/L)[:,None,None]
    return np.stack([-.5*(d+np.log(L)+H[:,0,0]),eps*H[:,0,1],eps**2*H[:,1,1]],axis=-1)
def grid(y,f,eps,p=5,physical=False,noise='hf',points=1,scale=1.,thermal=R,detune=1.3):
    v=scale*(f['v'] if noise=='hf' else f['old'].mean(1))
    u,w=np.polynomial.legendre.leggauss(points)
    z=f['speed'][None,:] if points==1 else ((1.125+.625*u)**2)[:,None]*np.ones((1,len(v)))
    m=expectations(y,f,eps,p,physical)
    data=[]
    for shared in (False,True):
        for s,q in zip(z,w*.5):
            S=diffusion(f,eps,shared,s,thermal)
            cov=calculate(f,S,v,eps,p,thermal,physical)
            G,d=condition(f,cov,m,shared)
            g=convert(G,d,eps,detune)
            g[:,0]+=np.log(q)
            data.append(g)
    return np.stack(data,1)
def verify():
    eps=.06
    y=sa.draw(8,901000000,eps,1.,view='raw')[:,0]
    f=fetch(y,eps)
    err=dict(basis=0.,force=0.,oracle=0.,log=0.,raw=0.)
    g=np.random.default_rng(901000020)
    r=force(f['z']).mean(2)
    a,b=f['z'].transpose(2,0,1)
    t=np.stack([1j*a.conj()*b/np.sqrt(2.),.5j*a*a/np.sqrt(2.)],-1)
    err['force']=abs(r[...,::2]+1j*r[...,1::2]-t).max()
    for p in (1,5,12):
        D,W,H,E=precompute(p)
        N=basis(p)
        err['basis']=max(err['basis'],abs(N.T@C).max(),abs(N.T@N-np.eye(p)).max())
        X=g.standard_normal((P,4))
        h=g.standard_normal(4)+np.cumsum(X,axis=0)-X
        obs=np.sqrt(2.)*(h*C).sum(1)
        err['raw']=max(err['raw'],abs(obs@N-np.einsum('rab,rb->a',D[:,8:],X)).max())
        for phy in (False,True):
            v=expectations(y,f,eps,p,phy)
            for shared in (False,True):
                S=diffusion(f,eps,shared,f['speed'])
                A=calculate(f,S,f['v'],eps,p,R,phy)
                G,d=condition(f,A,v,shared)
                for i in (0,1):
                    V=v[0][i]
                    Y=np.vstack([((v[2] if shared else v[1])[i])]).reshape(44)
                    X=np.vstack([(V[:-1,:4]+V[1:,4:8]).reshape(44,3),V[:,8:].reshape(-1,3)])
                    X[:44,0]+=Y
                    COV=np.zeros((len(X),len(X)))
                    for j in range(12):
                        M=np.zeros((len(X),8+p))
                        if j<11:M[j*4:j*4+4,:4]=f['rot'][i,j]
                        if j:M[j*4-4:j*4,4:8]=f['rot'][i,j]
                        M[44+j*p:44+(j+1)*p,8:]=np.eye(p)
                        COV+=M@A[i,j]@M.T
                    T=X.T@np.linalg.solve(COV,X)
                    err['oracle']=max(err['oracle'],abs(G[i]-T).max())
                    err['log']=max(err['log'],abs(d[i]-np.linalg.slogdet(COV)[1]))
    print(err);assert max(err.values())<1.e-8
    record('sideband_check',err)
if __name__=='__main__':verify()
