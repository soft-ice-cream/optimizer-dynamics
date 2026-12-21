"""Observation-weighted covariance of slowly varying modes under a scalar carrier sum.

Polarization at the measured centres is a local approximation. The covariance identity
for fixed bases, frozen diffusion and the real Fourier window is exact.
"""
from common import *
from scipy.special import logsumexp
import sensor_avg as sa
P=16
J=np.eye(4)
C=np.column_stack([v for z in sa.CARRIER.T for v in (z.real,-z.imag)])
B=2./P*np.einsum('ri,rj->rij',C,C)
PRE=np.cumsum(B,axis=0)
A=PRE.mean(0)
T=np.einsum('rij,rkl->ikjl',PRE,PRE).reshape(16,16)/P
U,V=np.polynomial.legendre.leggauss(4)
K=.62+.34*U
GAM=.1375
R=GAM*.465
OMEGA=np.array([1.,2.])*2*np.pi/P
FIL=np.convolve([1.,-2*np.cos(OMEGA[0]),1.],[1.,-2*np.cos(OMEGA[1]),1.])
POWER=np.sum(FIL**2)
SIDE=(abs(np.cumsum(FIL[:,None]*np.exp(1j*np.arange(5)[:,None]*OMEGA),axis=0)[:-1])**2).sum(0)
def tr(x):return x.swapaxes(-2,-1)
def mat(a,b):return (a@b[...,None])[...,0]
def fetch(y,eps):
    n=len(y)
    if y.ndim!=3 or y.shape[-1]!=P or y.shape[1]<3 or not np.isrealobj(y) or not np.isfinite(y).all():
        raise ValueError('Expected finite real displacement blocks [record, cycle>=3, 16].')
    z=y@sa.BASIS
    if (np.abs(z)<1.e-12).any():
        raise ValueError('No measurable carrier in one or more cycles. Check the recording before scoring.')
    rad=np.maximum(abs(z),.04)
    u=z/np.maximum(abs(z),1.e-12)
    t=np.angle(z[:,1:]*z[:,:-1].conj())
    r=np.maximum(.2,rad)
    f=np.lib.stride_tricks.sliding_window_view(y.reshape(n,-1),5,axis=-1)@FIL
    vhi=np.mean(f*f,1)/(POWER*P)
    I=np.mean(r**2,1)
    old=np.clip(.8*((np.diff(rad,n=2,axis=1)**2).mean(1)-2*R*eps)/6.+.2*(.018**2+.018*.16+.16**2)/3.,.018**2,.16**2)
    power=(t*t).mean(1)
    def clock_est(v):
        a=(power-(R*eps+2*v)/I)/eps
        return np.clip(.3*1.125**2+.7*.75*(a[:,0]+.25*a[:,1]),.5**2,1.75**2)
    v=vhi
    for _ in range(2):
        speed=clock_est(v[:,None])
        offset=eps/(P*P*POWER)*((2*R+I*np.array([1.,4.])*speed[:,None])@SIDE)
        v=np.clip(vhi-offset,.018**2,.16**2)
    rot=np.zeros((n,z.shape[1],4,4))
    for i in (0,1):
        p=u[:,:,i];j=2*i
        rot[:,:,j,j]=rot[:,:,j+1,j+1]=p.real
        rot[:,:,j,j+1]=p.imag;rot[:,:,j+1,j]=-p.imag
    h=u[:,:,1]*(u[:,:,0].conj()**2)
    a,b=r.transpose(2,0,1)
    v1=a*b/np.sqrt(2.)
    v2=.5*a*a/np.sqrt(2.)
    g=np.stack([-v1*h.imag,v1*h.real,v2*h.imag,v2*h.real],-1)
    delta=np.zeros_like(g);delta[:,:,3]=b
    base=np.zeros_like(g)
    base[:,:,::2]=eps*(-GAM*r+R*.5/r)
    Q=rot@A@tr(rot)
    def blend(x):
        ox=mat(Q,x)
        return ox[:,:-1]+(x-ox)[:,1:]
    rm=.5*(r[:,1:]+r[:,:-1])
    psi=np.angle(h[:,1:]*h[:,:-1].conj())
    d=np.empty_like(g[:,:-1])
    d[:,:,::2]=np.diff(rad,axis=1)
    d[:,:,1::2]=rm*t
    e=d-blend(base)
    alt=e.copy()
    alt[:,:,3]+=rm[:,:,1]*(2*t[:,:,0]+psi-t[:,:,1])
    M=np.stack([e,blend(g),blend(delta)],axis=-1)
    N=M.copy();N[:,:,:,0]=alt
    return dict(z=z,rad=rad,r=r,u=u,t=t,I=I,vhi=vhi,old=old,speed=speed,v=v,
                rot=rot,Q=Q,h=h,g=g,d=d,M=M,N=N)
def diffusion(f,eps,shared,speed2,thermal=R):
    a,b=f['r'].transpose(2,0,1)
    n=len(a)
    if np.ndim(speed2):speed2=np.asarray(speed2)[:,None]
    q=np.zeros((n,a.shape[1],4,4))
    q[:,:,1,1]=a*a
    q[:,:,3,3]=4*b*b
    if shared:q[:,:,1,3]=q[:,:,3,1]=2*a*b
    return eps*(q*np.asarray(speed2)[...,None,None]+J*np.asarray(thermal)[...,None,None])
def covariance(f,S,v,mode='window'):
    # PRE[h] is the part of increment h entering an observed inter-period change at its left end.
    Q=f['Q'];O=f['rot']
    if mode=='window':
        X=tr(O)@S@O
        L=O@((X.reshape(-1,16)@T.T).reshape(S.shape))@tr(O)
        H=Q@S
    elif mode=='rectangle':
        L=((np.arange(1,17)/16)**2).mean()*S
        H=(17/32)*S
    elif mode=='point':
        L=.5*S;H=L
    else:raise KeyError(mode)
    R0=L+v[:,None,None,None]*J
    R1=S-H-tr(H)+R0
    up=tr(H)-R0
    return R0[:,:-1]+R1[:,1:],up[:,1:-1]
def block(diag,up,M):
    # Gaussian elimination via successive 4 x 4 Schur complements.
    ddet=0.;G=0.
    for j in range(diag.shape[1]):
        D=diag[:,j];Y=M[:,j]
        if j:
            H=tr(up[:,j-1])@inv
            D=D-H@up[:,j-1];Y=Y-H@res
        inv=np.linalg.inv(D)
        s,log=np.linalg.slogdet(D)
        assert (s==1).all()
        ddet+=log
        res=Y
        G=G+tr(Y)@inv@Y
    return G,ddet
def cell(f,eps,shared,speed2,v,mode='window',thermal=R,detune=1.3):
    S=diffusion(f,eps,shared,speed2,thermal)
    diag,U=covariance(f,S,v,mode)
    G,L=block(diag,U,f['N' if shared else 'M'])
    k=(eps*detune)**2/3.
    H=1.+k*G[:,2,2]
    B=G[:,:2,:2]-(G[:,:2,2,None]*G[:,None,2,:2])*(k/H)[:,None,None]
    return np.stack([-.5*(L+np.log(H)+B[:,0,0]),eps*B[:,0,1],eps**2*B[:,1,1]],axis=-1)
def cells(f,eps,mode='window',noise='hf',points=1,scale=1.,thermal=R,detune=1.3):
    v=f['v'] if noise=='hf' else f['old'].mean(1)
    u,w=np.polynomial.legendre.leggauss(points)
    z=f['speed'][None,:] if points==1 else ((1.125+.625*u)**2)[:,None]*np.ones((1,len(v)))
    data=[]
    for shared in (False,True):
        for s,q in zip(z,w*.5):
            g=cell(f,eps,shared,s,v*scale,mode,thermal,detune)
            g[:,0]+=np.log(q)
            data.append(g)
    return np.stack(data,1)
def score(grid,lam,temperature=1.,contrast=1.):
    p,a,b=grid.transpose(2,0,1)
    p=p*temperature
    k=lam*K
    t=contrast*a[:,:,None]*k
    L=np.logaddexp(t,-t)-np.log(2.)-.5*contrast*b[:,:,None]*k*k
    return logsumexp(p+logsumexp(L+np.log(.5*V),axis=2),axis=1)-logsumexp(p,axis=1)
def verify():
    g=np.random.default_rng(900000000)
    y=sa.draw(17,900000000,.06,.5,view='raw')[:,0]
    f=fetch(y,.06)
    o=f['rot']
    a,b=0.,0.
    c=0.
    for shared in (0,1):
        S=diffusion(f,.06,shared,f['speed'])
        D,U=covariance(f,S,f['v'])
        M=f['N' if shared else 'M']
        G,H=block(D,U,M)
        k=cell(f,.06,shared,f['speed'],f['v'])
        for i in range(6):
            z=np.zeros((44,44))
            for j in range(12):
                E=o[i,j]@PRE@o[i,j].T
                dx=slice(4*j,4*j+4)
                prev=slice(4*j-4,4*j)
                v=f['v'][i]*J
                def cov(A,B):return np.einsum('rij,jk,rlk->il',A,S[i,j],B)/P
                if j<11:z[dx,dx]+=cov(E,E)+v
                if j>0:z[prev,prev]+=cov(J-E,J-E)+v
                if 0<j<11:
                    z[prev,dx]+=cov(J-E,E)-v
                    z[dx,prev]+=z[prev,dx].T
            R=M[i].reshape(44,3)
            l=np.linalg.slogdet(z)[1]
            a=max(a,np.max(abs(R.T@np.linalg.solve(z,R)-G[i])),abs(l-H[i]))
            z=z+(.06*1.3)**2/3.*np.outer(R[:,2],R[:,2])
            q=R.T@np.linalg.solve(z,R)
            v=[-.5*(np.linalg.slogdet(z)[1]+q[0,0]),.06*q[0,1],.06**2*q[1,1]]
            b=max(b,abs(k[i]-v).max())
    delta=g.normal(size=(4,12,16,4));init=g.normal(size=(4,4))
    end=init[:,None,:]+np.cumsum(delta.sum(2),axis=1)
    begin=np.concatenate([init[:,None,:],end[:,:-1]],axis=1)
    X=begin[:,:,None,:]+np.cumsum(delta,axis=2)-delta
    proj=np.einsum('rij,ntrj->nti',B,X)
    z=np.einsum('rij,ntrj->nti',PRE,delta[:,:-1])+np.einsum('rij,ntrj->nti',J-PRE,delta[:,1:])
    c=abs(np.diff(proj,axis=1)-z).max()
    mask=abs(f['t'][:,:,1]-2*f['t'][:,:,0])<np.pi
    unwrap=abs(f['M'][mask]-f['N'][mask]).max()
    v=dict(direct=a,cell=b,projection=c,basis=abs(PRE[-1]-J).max(),unwrap=unwrap)
    assert max(v.values())<2.e-9
    record('window_check',v);print(v)
if __name__=='__main__':verify()
