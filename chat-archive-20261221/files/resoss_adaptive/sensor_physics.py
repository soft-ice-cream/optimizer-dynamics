"""The observer sees one or two real displacements at 16 samples per low-mode period."""
from common import *
from systems import params,noise
import physical_gpu as phys
import torch
P=16
FREQ=np.array([1.,2.])
CARRIER=np.exp(2j*np.pi*np.arange(P)[:,None]*FREQ/P)
BASIS=CARRIER.conj()*(np.sqrt(2.)/P)
def project(y):
    if y.ndim==3:return y@BASIS
    if y.ndim==4:return np.einsum('ntsj,sj->ntj',y,BASIS)
    raise ValueError(y.shape)
def integrate(p,e,eps,device):
    periods=len(e)//32
    assert periods>=1 and len(e)==periods*32
    X=phys.arguments(p,eps,device)
    x,y,v,w,k,ax,ay,sx,sy,b,phase,shared=X
    pos=[];center=[]
    for j in range(periods*32):
        if j%2==0:pos.append(torch.stack([x,y],-1))
        if j%32==16:center.append(torch.stack([torch.complex(x,-v),torch.complex(y,-w)],-1))
        ex,ey,c1,c2=e[j].unbind(0)
        h=k*x
        v=(v-2*h*y)*ax+sx*ex
        w=(w-h*x)*ay+sy*ey
        f=2*np.pi/32+b*c1
        g=phase+2*b*torch.where(shared,c1,c2)
        cf,sf=f.cos(),f.sin();cg,sg=g.cos(),g.sin()
        x,v=x*cf+v*sf,v*cf-x*sf
        y,w=y*cg+w*sg,w*cg-y*sg
        h=k*x
        v=v-2*h*y
        w=w-h*x
    history=torch.stack(pos,1).reshape(len(x),periods,P,2).cpu().numpy()
    clean=torch.stack(center,1).cpu().numpy()/np.sqrt(2.)
    assert np.isfinite(history).all() and (abs(clean)**2).sum(2).max()<200.
    return history,clean
def observations(y,x,p,s):
    # Shared sensor noise scale; same per-real Fourier-coordinate marginal variance in all three views.
    std=np.sqrt(P)*p['sigma'][:,0,None,None]
    g=np.random.default_rng(s+2)
    a=std*g.standard_normal(y.shape[:3]);b=std*g.standard_normal(y.shape[:3])
    single=y.sum(-1)+a
    multi=y+np.stack([a,b],-1)
    return dict(raw=single,single=project(single),dual=project(multi),ideal=x+project(a))
def draw(n,s,eps,lam,device='cuda',stress=False,on=True,periods=12):
    p=params(n,s,stress)
    p['kappa']=np.random.default_rng(s+8).uniform(.28,.96,n)*np.random.default_rng(s+9).choice([-1.,1.],n)*lam*on
    p['nonlinear'][:]=on
    g=torch.Generator(device=device).manual_seed(s+1)
    e=torch.randn((periods*32,4,n),device=device,dtype=torch.float64,generator=g)
    a,b=integrate(p,e,eps,device)
    return observations(a,b,p,s)
def verify(device):
    n=64;s=765000000
    p=params(n,s,False)
    u=np.random.default_rng(s+1).standard_normal((384,n,4))
    e=torch.as_tensor(np.ascontiguousarray(u.transpose(0,2,1)),device=device)
    z,q=integrate(p,e,.06,device)
    # Direct CPU implementation with the reference kick and rotation utilities.
    x=p['q'].copy();v=p['p'].copy()
    rate=.06/32
    k=.5*p['kappa']*rate
    a=np.exp(-2*p['gamma']*rate)
    b=np.sqrt(p['force']*(1.-a*a))
    phase=FREQ[None]*2*np.pi/32+p['delta'][:,None]*np.array([0.,rate])
    delta=p['clock'][:,None]*FREQ*np.sqrt(rate)
    Y=[];Z=[]
    for j in range(384):
        if j%2==0:Y.append(x.copy())
        if j%32==16:Z.append((x-1j*v)/np.sqrt(2.))
        u[j,p['shared'],3]=u[j,p['shared'],2]
        levels.gen.v_kick(v,x,k)
        v=a*v+b*u[j,:,:2]
        x,v=levels.gen.rotate(x,v,phase+delta*u[j,:,2:])
        levels.gen.v_kick(v,x,k)
    err=max(abs(z.reshape(n,-1,2)-np.stack(Y,1)).max(),abs(q-np.stack(Z,1)).max())
    A=(p['q']-1j*p['p'])/np.sqrt(2.)
    y=np.sqrt(2.)*(A[:,None,:]*CARRIER).real
    recovery=abs(project(y.sum(-1)[:,None])[:,0]-A).max()
    M=np.column_stack([BASIS.real,BASIS.imag])
    orthog=abs(P*M.T@M-np.eye(4)).max()
    assert max(err,recovery,orthog)<1.e-11
    check=dict(device=device,cpu=err,carrier=recovery,orthogonal=orthog)
    record('sensor_physics_check',check);print(check)
if __name__=='__main__':verify('cuda' if torch.cuda.is_available() else 'cpu')
