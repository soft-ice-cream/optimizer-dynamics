"""Synthesize oscillator networks from uncoupled, noisy displacement recordings only."""
from common import *
import node_physics as phy
from period_core import njit
from math import sqrt,cos,sin,pi
from node_features import basis
P,S=16,32
@njit
def _physical(q0,p0,a,b,sigma,theta,eta,error,A,strength,h):
    n,N,K,P=error.shape
    out=np.empty_like(error)
    old=np.empty(N);v=np.empty(N);kicks=np.empty(N)
    for i in range(n):
        old[:]=q0[i];v[:]=p0[i]
        for k in range(K):
            for j in range(S):
                t=k*S+j
                for l in range(N):
                    u=0.
                    if strength:
                        for r in range(N):u+=A[i,l,r]*old[r]
                    kicks[l]=h*(1. if t else .5)*strength*u
                for l in range(N):
                    if j%2==0:out[i,l,k,j//2]=old[l]+sqrt(P)*sigma[i,l]*error[i,l,k,j//2]
                    pm=(v[l]-kicks[l])*a[i,l]+b[i,l]*eta[t,i,l]
                    c=cos(theta[t,i,l]);s=sin(theta[t,i,l])
                    old[l],v[l]=c*old[l]+s*pm,c*pm-s*old[l]
    return out
def simulate(n,N,K,seed,eps=.06,strength=1.,stress=False,paired=True,prob=.5):
    x=phy.parameters(n,N,seed,eps,stress)
    g=np.random.default_rng(seed+1)
    eta=g.standard_normal((K*S,n,N))
    c=g.standard_normal((K*S,n,N))
    theta=2.*np.pi/S+x['h']*x['delta'][None]+c*np.sqrt(x['h'])*x['speed'][None]
    noise=g.standard_normal((n,N,K,P))
    A=phy.bernoulli(n,N,seed+2,prob)
    def run(lam):
        return _physical(x['q0'],x['p0'],x['a'],x['b'],x['sigma'],theta,eta,noise,A,lam,x['h'])
    out={'real':run(strength),'A':A}
    if paired:
        true=(theta-2.*np.pi/S).reshape(K,S,n,N)
        offset=true.reshape(K*S,n,N).cumsum(0)
        phase=offset[np.arange(K)*S+S//2-1].transpose(1,2,0)
        out.update(free=run(0.),clock=np.diff(phase,axis=2),gamma=x['gamma'])
    return out
def measured(y):
    if y.ndim!=4 or y.shape[-1]!=P or y.shape[2]<5:raise ValueError('Require [batch,n,K,16]')
    return y@basis(P)
def shifts(y,eps,mode):
    z=measured(y)
    n,N,K=z.shape
    da=np.angle(z[:,:,1:]*z[:,:,:-1].conj())
    if mode=='constant':return np.zeros_like(da)
    if mode=='frequency':
        v=np.angle(np.sum(z[:,:,1:]*z[:,:,:-1].conj(),axis=-1))
        return np.broadcast_to(v[...,None],da.shape)
    if mode in ('linear','chirp','cubic'):
        a=np.vander(np.linspace(-1.,1.,K),{'linear':2,'chirp':3,'cubic':4}[mode])
        F=a@np.linalg.pinv(a)
        return np.diff(np.unwrap(np.angle(z),axis=2)@F,axis=2)
    if mode=='phase':return da
    if mode=='shuffled':return np.roll(da,1,axis=1)
    if mode=='filter':
        # Use measured increments only. The posterior is a working local
        # Gaussian approximation to angle drift, spin, heat and sensor noise.
        from transport import geometry
        obs=geometry(y.reshape(n*N,K,P),eps)
        v=obs['speed'].reshape(n,N)
        noise=obs['sigma'].reshape(n,N)
        r2=np.maximum(abs(z)**2,.05)
        heat=.1375*.465
        D=.5*heat*eps*(1./r2[:,:,:-1]+1./r2[:,:,1:])
        M=noise[:,:,None]/r2
        # Tridiagonal covariance plus a rank-one drift uncertainty.
        diag=eps*v[:,:,None]+D+M[:,:,:-1]+M[:,:,1:]
        sub=-M[:,:,1:-1]
        h=np.stack([da,np.ones_like(da)],axis=-1)
        u=diag.copy()
        for j in range(1,K-1):
            coeff=sub[:,:,j-1]/u[:,:,j-1]
            u[:,:,j]-=coeff*sub[:,:,j-1]
            h[:,:,j]-=coeff[...,None]*h[:,:,j-1]
        h[:,:,-1]/=u[:,:,-1,None]
        for j in range(K-3,-1,-1):
            h[:,:,j]=(h[:,:,j]-sub[:,:,j,None]*h[:,:,j+1])/u[:,:,j,None]
        drift=eps*eps*1.3**2/3.
        level=drift*h[...,0].sum(-1)/(1.+drift*h[...,1].sum(-1))
        return eps*v[...,None]*(h[...,0]-level[...,None]*h[...,1])+level[...,None]
    raise KeyError(mode)
def replay(y,A,eps=.06,strength=1.,mode='phase',clock=None,gamma=.1375,wave=False):
    """The 'known' diagnostic alone takes an externally supplied clock."""
    if eps<=0. or not np.isfinite(y).all():raise ValueError('Invalid recordings')
    n,N,K=y.shape[:3]
    if A.shape!=(n,N,N) or not np.allclose(A,A.swapaxes(-1,-2)):raise ValueError('Symmetric graph required')
    if mode!='known' and clock is not None:raise ValueError('Hidden clocks allowed only in the diagnostic')
    da=shifts(y,eps,mode) if mode!='known' else np.asarray(clock)
    if da.shape!=(n,N,K-1):raise ValueError('Incomplete phase evolution')
    z=measured(y)
    H=.5j*eps*strength*A
    D=np.linalg.inv(np.eye(N)[None]-.5*H)
    G=np.exp(1j*da-np.broadcast_to(gamma,(n,N))[...,None]*eps)
    b=np.zeros_like(z[:,:,0])
    shift=np.empty_like(z)
    change=np.empty_like(z)
    for j in range(K):
        x=(D@(z[:,:,j]+b)[...,None])[...,0]
        delta=(H@x[...,None])[...,0]
        change[:,:,j]=delta
        shift[:,:,j]=b+.5*delta
        if j<K-1:b=G[:,:,j]*(b+delta)
    t=np.arange(P)/P
    carrier=np.exp(2j*np.pi*t)
    if wave:
        # A within-cycle linear approximation of the varying phase and response.
        left=np.concatenate([da[:,:,:1],da],axis=2)
        right=np.concatenate([da,da[:,:,-1:]],axis=2)
        r=t-.5
        a=np.where(r>=0.,right[...,None],left[...,None])
        increment=np.exp((1j*a-np.broadcast_to(gamma,(n,N))[:,:,None,None]*eps)*r)
        ref=(shift[...,None]+r*change[...,None])*increment
    else:ref=shift[...,None]
    result=y+np.sqrt(2.)*(carrier*ref).real
    if not np.isfinite(result).all():raise ArithmeticError('Unstable replay')
    return result
def compare():
    rows=[]
    for n in (5,10):
        for k,stress in enumerate((False,True)):
            seed=1700000000+n*10000+100*k
            d=simulate(40,n,12,seed,stress=stress)
            y,w=phy.draw(40,n,seed,.06,1.,stress=stress)
            near=np.max(abs(y-d['real']))
            assert near<2.e-11
            Pm=np.random.default_rng(seed+6).permutation(n)
            A=d['A'];v=d['free']
            for mode in ('constant','frequency','chirp','phase','filter'):
                a=replay(v,A,mode=mode)
                b=replay(v[:,Pm],A[:,Pm][:,:,Pm],mode=mode)
                err=np.max(abs(a[:,Pm]-b))
                zero=np.max(abs(replay(v,A,strength=0.,mode=mode)-v))
                assert max(err,zero)<1.e-10
                rows.append(dict(n=n,stress=stress,mode=mode,reference=near,perm=err,zero=zero))
    save('replay_check',rows)
if __name__=='__main__':compare()
