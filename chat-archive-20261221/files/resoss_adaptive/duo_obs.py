"""Two-parameter approximate likelihoods. The student only receives features(y,m,tau)."""
from common import np
from period_shift import mask,TAU
import period_readout as pr
from posterior_gate import AMP
from scipy.special import expit
def basis(y,m,tau=TAU):
    z=y.transpose(0,2,1)
    r=abs(z);d=z[:,:,1:]*z[:,:,:-1].conj()
    da=np.angle(d)
    rm=np.maximum(.2,.5*(r[:,:,:-1]+r[:,:,1:]))
    v=z[:,:,:-1]/np.maximum(1.e-8,r[:,:,:-1])
    vm=v*np.exp(.5j*da)
    b=vm[:,1]*vm[:,0].conj()**m
    coeff=2.**(-.5*(m+1))
    amp=coeff*np.stack([m*rm[:,0]**(m-1)*rm[:,1],rm[:,0]**m],axis=1)
    dr=b.imag[:,None]*amp
    dr[:,0]*=-1.
    dt=b.real[:,None]*amp
    return r,da,rm,dr,dt
def features(y,m,tau=TAU):
    """The same clock mixture as the one-parameter baseline along theta1=theta2."""
    if y.ndim!=3 or y.shape[2]!=2 or not np.iscomplexobj(y):raise ValueError('Expect two complex readings per cycle')
    v=pr.features(y,m,tau)
    n,K=y.shape[:2];T=K-1;eps=tau/K
    r,da,rm,fr,ft=basis(y,m,tau)
    var=v['even'][:,11:13]
    I=np.eye(T)
    N=np.eye(T,k=-1)+np.eye(T,k=1)
    W=2.*I/3.+N/6.
    Q=eps*pr.D*W+var[:,:,None,None]*(2.*I-N)
    a=Q/(rm[:,:,:,None]*rm[:,:,None,:])
    U=a[:,1]+m*m*a[:,0]+eps**2*1.3**2/3.
    rel=np.angle(np.exp(1j*(da[:,1]-m*da[:,0])))
    A=eps*(ft/rm).transpose(0,2,1).copy()
    A[:,:,0]*=-m
    inv=np.linalg.solve(U,A)
    sp=np.einsum('nki,nk->ni',inv,rel)
    hp=inv.transpose(0,2,1)@A
    sr=v['odd'][:,:2];st=v['odd'][:,2:4]
    hr=v['even'][:,:2];ht=v['even'][:,2:4]
    s=np.stack([sr+st,sr+sp],axis=1)
    h=np.stack([(hr+ht)[:,:,None]*np.eye(2),hr[:,:,None]*np.eye(2)+hp],axis=1)
    p=v['even'][:,8]
    if not np.allclose(s.sum(-1),v['odd'][:,5:7],atol=1.e-8)or not np.allclose(h.sum((-1,-2)),v['even'][:,5:7],atol=1.e-8):
        raise ArithmeticError('Clock decomposition must recover the common-gain model.')
    v['odd']=np.column_stack([v['odd'],sp,(p[:,None]*s[:,1]+(1.-p[:,None])*s[:,0])])
    v['even']=np.column_stack([v['even'],hp[:,0,0],hp[:,1,1],hp[:,0,1],sp**2,sp[:,0]*sp[:,1]])
    return dict(odd=v['odd'],even=v['even'],s=s,h=h,p=p)
def natural(s,h,amp=AMP):
    return np.stack([s[...,0]*amp,s[...,1]*amp,-amp*amp*h[...,0,0]/3.,
              -amp*amp*h[...,0,1],-amp*amp*h[...,1,1]/3.],axis=-1)
def constant(h,amp=AMP):
    return -amp**2*(h[...,0,0]+h[...,1,1])/6.
def teacher(data,m,y,tau=TAU):
    n,T=y.shape[:2]
    q,p,F,G,det,nu,sig=data[:7]
    x=(q-1j*p)/np.sqrt(2.)
    z=np.concatenate([x[:,None,:],y],axis=1)
    r,da,rm,fr,ft=basis(z,m,tau)
    pair=mask(data)
    eps=tau/T
    time=np.full(T,eps);time[0]*=.5
    heat=F*G
    rad=np.diff(r,axis=-1)+time*(G[:,:,None]*rm-.5*heat[:,:,None]/rm)
    tan=rm*(da-time*det[:,:,None])
    I=np.eye(T);N=np.eye(T,k=1)+np.eye(T,k=-1)
    W=eps*(2.*I/3.+N/6.)
    W[0,0]*=.5
    L=2.*I-N;L[0,0]=1.
    Q=heat[:,:,None,None]*W+sig[:,:,None,None]**2*L
    f=time*fr
    h=time*ft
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
    # Averaged energy for both force components, before and after sharing with the clocks.
    hdiag=(fr**2+ft**2)/heat[:,:,None]
    Mheat=(hdiag.sum(2)*eps)[:,:,None]*np.eye(2)
    a=(ft*R)/heat[:,:,None]
    b=R**2/heat[:,:,None]
    gain=((a*a)/(1.+b)).sum(2)[:,:,None]*np.eye(2)
    t=a[pair]/np.sqrt(1.+b[pair].sum(1,keepdims=True))
    gain[pair]=t@t.transpose(0,2,1)
    M=Mheat-eps*gain
    return dict(s=s,H=H,M=M,Mheat=Mheat)
