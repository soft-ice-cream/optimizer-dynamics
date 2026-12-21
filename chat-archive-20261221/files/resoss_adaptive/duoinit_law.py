"""Two-gain working law computed from observation differences and static regimes."""
from common import np
from period_core import TAU
from period_shift import mask
from duo_obs import basis

def static_law(data,m,y,tau=TAU,*,shared=None):
    """s,H define s.T@theta-.5*theta.T@H@theta using no true initial state.

    M and Mheat are local energy proxies, not upper bounds on score variance.
    M is projected above H in Loewner order for use in duo_precision.gate.
    """
    n,K=y.shape[:2]
    if K<2 or y.ndim!=3 or y.shape[-1]!=2 or not np.iscomplexobj(y):
        raise ValueError("At least two periods of complex observations are required")
    if m not in (1,2,3) or tau<=0. or not np.isfinite(tau):
        raise ValueError("Invalid design")
    F,G,det,nu,sig=data[2:7]
    pair=mask(data) if shared is None else np.asarray(shared,dtype=np.bool_)
    if pair.shape!=(n,):raise ValueError("Bad clock mask")
    eps=tau/K
    T=K-1
    r,da,rm,fr,ft=basis(y,m,tau)
    heat=F*G
    rad=np.diff(r,axis=-1)+eps*(G[:,:,None]*rm-.5*heat[:,:,None]/rm)
    tan=rm*(da-eps*det[:,:,None])
    I=np.eye(T)
    L=np.eye(T,k=1)+np.eye(T,k=-1)
    W=eps*((2./3.)*I+L/6.)
    Q=heat[:,:,None,None]*W+sig[:,:,None,None]**2*(2.*I-L)
    f=eps*fr
    h=eps*ft
    v=np.linalg.solve(Q,f[...,None])[...,0]
    sr=(v*rad).sum(-1)
    hr=(v*f).sum(-1)
    R=nu[:,:,None]*rm
    U=Q+R[:,:,:,None]*W*R[:,:,None,:]
    B=pair[:,None,None]*R[:,0,:,None]*W*R[:,1,None,:]
    V=np.concatenate([np.concatenate([U[:,0],B],-1),np.concatenate([B.swapaxes(-1,-2),U[:,1]],-1)],-2)
    A=(h[:,:,:,None]*np.eye(2)[None,:,None,:]).reshape(n,2*T,2)
    v=np.linalg.solve(V,A)
    s=sr+np.einsum('nki,nk->ni',v,tan.reshape(n,-1))
    H=hr[:,:,None]*np.eye(2)+(A.transpose(0,2,1)@v)
    H=.5*(H+H.swapaxes(1,2))
    # Approximate integrated energy in rotating coordinates on the measured
    # difference interval. A common clock removes a rank-one direction.
    hdiag=(fr**2+ft**2)/heat[:,:,None]
    Mheat=(hdiag.sum(2)*eps)[:,:,None]*np.eye(2)
    a=(ft*R)/heat[:,:,None]
    b=R**2/heat[:,:,None]
    gain=((a*a)/(1.+b)).sum(2)[:,:,None]*np.eye(2)
    if np.any(pair):
        t=a[pair]/np.sqrt(1.+b[pair].sum(1,keepdims=True))
        gain[pair]=t@t.transpose(0,2,1)
    proxy=Mheat-eps*gain
    lam,vec=np.linalg.eigh(proxy-H)
    M=H+(vec*np.maximum(lam,0.)[:,None,:])@vec.swapaxes(1,2)
    return dict(s=s,H=H,M=M,Mheat=Mheat,Mraw=proxy)
