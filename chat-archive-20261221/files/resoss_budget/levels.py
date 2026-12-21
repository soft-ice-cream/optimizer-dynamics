"""High and low laws on a coupled Gaussian space. No optimizer or file writes to old experiments."""
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'reference' if (ROOT/'reference').exists() else ROOT.parent/'resoss_rederive'
sys.path.insert(0,str(BASE))
from decompose import gradients
from bridge import gen,np,init,expose,unit,F,labels,GRID,K,moment,orbit,trajectory,whiten,rows
from readout import W,expit
from cost import horizon
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
S=32
H=11
FOURIER=(-1j*np.sqrt(2./S))*np.exp(-2j*np.pi*np.arange(S)[:,None]*K/S)
EPS=.06
MODES={'avg':'average','d3':'3','d8':'8','none':'none'}
def setup(n,seed,stress=False):
    p=gen.setup(n,seed,stress)
    return p
def noise(p,seed,width):
    g=np.random.default_rng(seed)
    shape=(len(p['q']),width,2)
    return (g.normal(size=shape)+1j*g.normal(size=shape))*p['sigma'][:,None,:]
class Shared(np.random.Generator):
    """Save the fine normals when a second solver needs them. gen.simulate overwrites unused clock 2."""
    def __init__(self,seed):
        super().__init__(np.random.PCG64(seed))
        self.keep=[]
    def standard_normal(self,size):
        v=super().standard_normal(size)
        self.keep.append(v)
        return v
class Replay(np.random.Generator):
    def __init__(self,table):
        super().__init__(np.random.PCG64(99))
        self.table=iter(table)
    def standard_normal(self,size):
        v=next(self.table)
        assert v.shape==size
        return v
def high(p,seed,eps,frames,retain):
    rng=Shared(seed) if retain else seed
    z=gen.simulate(p,rng,eps=eps,frames=frames+1)
    return z,rng.keep if retain else None
def aggregate(p,rec,eps,s=8):
    """Exact law of the coarser momentum and clock innovations under aggregation."""
    assert S%s==0
    stride=S//s
    g=p['gamma']
    weights=np.exp((-2*eps/S)*np.arange(stride-1,-1,-1)[:,None,None]*g[None])
    weights/=np.sqrt((weights**2).sum(0))
    data=[]
    for j in range(0,len(rec),stride):
        u=np.stack(rec[j:j+stride])
        data.append(np.concatenate(((weights*u[:,:,:2]).sum(0),u[:,:,2:].sum(0)/np.sqrt(stride)),axis=-1))
    return Replay(data)
def carrier(k,n):
    u=np.exp(-2j*np.pi*k*np.arange(n)/n)*(-1j*np.sqrt(2./n))
    return np.array([u.real,u.imag])
def matched_matrix(k):
    v=carrier(k,8);u=carrier(k,32)
    d=np.kron(np.eye(8),.5*np.ones((1,4)))
    # Choose the unused orthogonal complement closest in Frobenius norm to box averages.
    left=np.linalg.qr(v.T,mode='complete')[0][:,2:]
    a,_,b=np.linalg.svd(left.T@d@(np.eye(32)-u.T@u),full_matrices=False)
    Q=v.T@u+left@a@b
    assert np.max(abs(Q@Q.T-np.eye(8)))<1.e-12 and np.max(abs(v@Q-u))<1.e-12
    return Q
MATCH=[matched_matrix(k) for k in [1,2]]
def matched(rec):
    data=[]
    for j in range(0,len(rec),S):
        u=np.stack(rec[j:j+S])
        a=u.reshape(8,4,-1,4).sum(axis=1)*.5
        for i,q in enumerate(MATCH):a[:,:,i]=q@np.ascontiguousarray(u[:,:,i])
        data.extend(a)
    return Replay(data)
def iso(p,eps):
    v=-np.expm1(-2*eps*p['gamma'])*p['force']*.5
    beta=p['clock'][:,None]*K*np.sqrt(eps)
    return np.sqrt(v),beta
def low_independent(p,seed,eps,count=H):
    v,b=iso(p,eps)
    u=np.random.default_rng(seed).standard_normal((count,len(v),6))
    u[:,p['shared'],5]=u[:,p['shared'],4]
    return v*(u[:,:,:2]+1j*u[:,:,2:4]),np.exp(1j*b*u[:,:,4:6])
def couple(p,rec,eps,style='white'):
    """Innovation before deterministic detuning (the independent draw has the same law)."""
    st,b=iso(p,eps)
    dt=eps/S
    base=K*2*np.pi/S+p['delta'][:,None]*np.array([0.,dt])
    if style=='white':
        d=np.exp(-p['gamma']*dt)
        amp=np.sqrt(p['force']*(1-d**2))
        damp=amp*np.exp(-dt*np.arange(S-1,-1,-1)[:,None,None]*p['gamma'])
    n=len(st);count=len(rec)//S
    w=np.empty((count,n,2),complex);rot=np.empty_like(w)
    for j in range(count):
        u=np.stack(rec[j*S:(j+1)*S])
        # The true simulator has already copied shared clock draws.
        c=u[:,:,2:];v=u[:,:,:2]
        rot[j]=np.exp(1j*b*c.sum(0)/np.sqrt(S))
        if style=='fourier':
            w[j]=st*(FOURIER[:,None,:]*v).sum(0)
        else:
            angle=np.empty_like(c)
            angle[0]=0.
            np.cumsum(base+b/np.sqrt(S)*c[:-1],axis=0,out=angle[1:])
            x=-damp*np.sin(angle);y=-damp*np.cos(angle)
            xx=(x*x).sum(0);yy=(y*y).sum(0)
            w[j]=whiten((x*v).sum(0),(y*v).sum(0),xx,(x*y).sum(0),yy,.5*(xx+yy))
    return w,rot
def skeleton_fn(p,eps,method):
    rate=-p['gamma']+1j*p['delta'][:,None]*np.array([0.,1.])
    if method=='none':
        a=np.exp(rate*eps)
        return lambda x:x*a
    if method in ('avg','average'):
        half=np.exp(.5*eps*rate)
        k=1j*eps*p['kappa']/np.sqrt(2.)
        km=k*np.exp(-2*eps*p['clock']**2*(~p['shared']))
        def step(x):
            a,b=(x*half).T
            u=a+.5*k*a.conj()*b;v=b+.25*k*a*a
            return np.stack([a+km*u.conj()*v,b+.5*km*u*u],-1)*half
        return step
    return lambda x:trajectory(p,x,steps=int(method),eps=eps,grid=(1,))[:,0]
def low_path(p,w,rot,eps,mode):
    det=np.exp(1j*p['delta'][:,None]*np.array([0.,eps]))
    step=skeleton_fn(p,eps,MODES[mode])
    z=[init(p)]
    for v,r in zip(w,rot):z.append((step(z[-1])+det*v)*r)
    return np.stack(z,axis=1)
def forecast(p,z,eps,mode):
    method=MODES[mode]
    if method=='none':return np.stack([moment(p,z,r,eps) for r in GRID],axis=1)
    m=horizon(p,z,eps,GRID,method)
    return np.stack([m[h] for h in GRID],1)
def future(p,z,seed,eps,method):
    """Original compensated law with shared simulation and vectorized exact whitening."""
    arg=expose(p,z)
    path,rec=high(arg,seed+3,eps,8,method not in ('rb','raw'))
    actual=path[:,GRID]
    if method=='raw':return labels(actual+noise(p,seed+4,4))
    y=F(actual,p['sigma'][:,None,:])
    if method=='rb':return y
    w,rot=couple(p,rec,eps)
    det=np.exp(1j*p['delta'][:,None]*np.array([0.,eps]))
    linear=np.exp(-eps*p['gamma'])*det
    if method=='orbit':
        pred=orbit(p,z,eps,grid=GRID)
        mu=forecast(p,z,eps,'avg')
        resid=np.zeros_like(z);rot0=np.ones_like(z)
        for j in range(8):
            resid=rot[j]*(linear*resid+det*w[j]);rot0*=rot[j]
            if j+1 in GRID:
                k=GRID.index(j+1)
                y[:,k]+=mu[:,k]-F(pred[:,k]*rot0+resid,p['sigma'])
        return y
    step=skeleton_fn(p,eps,{'step':'avg','anti':'avg','h3':'3','h8':'8'}[method])
    for j in range(1,9):
        m=step(z)
        z=(m+det*w[j-1])*rot[j-1]
        gaps=tuple(h-j for h in GRID if h>j)
        if method=='anti' and gaps:
            other=(m-det*w[j-1])*rot[j-1].conj()
            a=horizon(p,z,eps,gaps)
            b=horizon(p,other,eps,gaps)
        for k,h in enumerate(GRID):
            r=h-j
            if r<0:continue
            u=moment(p,z,r,eps)
            y[:,k]+=moment(p,m/linear,r+1,eps)-u
            if method=='anti' and r:
                y[:,k]-=.5*((a[r]-u)-(b[r]-moment(p,other,r,eps)))
    return y

# Low model names: 'true' means exact history + deterministic averaged continuation.
# 'mc8' means the coarser full stochastic chain, not the deterministic 8-kick skeleton.
def low(p,seed,eps,mode,rec=None,exact=None):
    style='fourier' if mode.endswith('_f') else 'white'
    base=mode.split('_')[0]
    if base=='true':
        s=exact if exact is not None else high(p,seed+1,eps,H,False)[0]
    elif base=='mc8':
        r=seed+1 if rec is None else (matched(rec) if mode=='mc8_match' else aggregate(p,rec,eps))
        s=gen.simulate(p,r,eps=eps,steps=8,frames=H+1)
    else:
        wr=low_independent(p,seed+1,eps) if rec is None else couple(p,rec,eps,style)
        s=low_path(p,*wr,eps,base)
    return s,forecast(p,s[:,-1],eps,'avg' if base in ('true','mc8') else base)
def sample(n,seed,stress,hm='step',mode=None,eps=EPS):
    p=setup(n,seed,stress)
    e=noise(p,seed+2,12)
    if hm is None:
        s,m=low(p,seed,eps,mode)
        return (s+e,m)
    z,rec=high(p,seed+1,eps,H,mode is not None and mode!='true')
    y=future(p,z[:,-1],seed,eps,hm)
    if mode is None:return (z+e,y)
    if mode=='true':return (z+e,y),(None,forecast(p,z[:,-1],eps,'avg'))
    s,m=low(p,seed,eps,mode,rec,z)
    return (z+e,y),(s+e,m)
