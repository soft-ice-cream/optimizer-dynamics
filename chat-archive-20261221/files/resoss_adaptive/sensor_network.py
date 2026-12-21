"""Full sign-marginal log ratio, learned precision on compact physical contrasts, and raw CNNs."""
from common import *
import sensor_score as ss
import sensor_avg as sa
import compact
import torch
from torch import nn
import torch.nn.functional as F
from scipy.special import logsumexp,expit
D=0.5*(.96+.28)
K=np.sqrt((.28**2+.28*.96+.96**2)/3.)
X,W=np.polynomial.legendre.leggauss(4)
NODES=(D+.34*X)/K
LOG_WEIGHTS=np.log(.5*W)

def variables(x,eps,lam):
    h,W,B,V,wp,bp,dp,wi,bi,di,p,ll,I,v,lock,C,rate=compact.contractions(x,eps,lam,True)
    angles=ss.hs.harmonic(x)
    q=angles@ss.TRAP
    q=np.where(abs(q)>1.e-10,ss.hs.unit(q),angles[:,0])
    def stats(a,b,d):return (q*a).real,np.maximum(0.,.5*(d+(h*b).real))
    polar=np.column_stack([*stats(W,B,V),*stats(wi,bi,di),*stats(wp,bp,dp),np.clip(ll,-12.,12.)])
    f=np.column_stack([I,v,C,rate,lock,p,np.clip(ll/6.,-6.,6.),np.log1p(V),np.log1p(di),np.log1p(dp)])
    return np.column_stack([polar,f])
def fixed(X):
    def branch(a,b):
        t=a[:,None]*NODES
        return logsumexp(LOG_WEIGHTS+np.logaddexp(t,-t)-np.log(2.)-.5*b[:,None]*NODES**2,axis=1)
    y,v,i,j,s,r,h=X[:,:7].T
    return np.logaddexp(branch(y+i,v+j)-np.logaddexp(0.,h),branch(y+s,v+r)-np.logaddexp(0.,-h))
class Ratio(nn.Module):
    """The neural net corrects three precisions and the clock-type log odds."""
    def __init__(self,p):
        super().__init__()
        self.scale=nn.Sequential(nn.Linear(p-7,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh(),nn.Linear(16,4))
        nn.init.zeros_(self.scale[-1].weight);nn.init.zeros_(self.scale[-1].bias)
        self.bias=nn.Parameter(torch.zeros(()))
        self.register_buffer('nodes',torch.tensor(NODES))
        self.register_buffer('weights',torch.tensor(LOG_WEIGHTS))
    def forward(self,z):
        y,v,i,j,s,r,h=z[:,:7].unbind(-1)
        co=torch.tanh(self.scale(z[:,7:]))
        a,b,c=(1.5*co[:,:3]).exp().unbind(-1)
        h=h+3.*co[:,3]
        def branch(t,u):
            x=t[:,None]*self.nodes
            q=torch.logaddexp(x,-x)-np.log(2.)
            return torch.logsumexp(self.weights+q-.5*u[:,None]*self.nodes.square(),dim=-1)
        return torch.logaddexp(branch(a*y+b*i,a*v+b*j)+F.logsigmoid(-h),
                            branch(a*y+c*s,a*v+c*r)+F.logsigmoid(h))+self.bias

class Block(nn.Module):
    def __init__(self,p,q,k,stride=1):
        super().__init__()
        self.layer=nn.Sequential(nn.Conv1d(p,q,k,stride,k//2,bias=False),nn.BatchNorm1d(q),nn.SiLU(),
            nn.Conv1d(q,q,3,1,1,bias=False),nn.BatchNorm1d(q))
        self.skip=nn.Identity() if p==q and stride==1 else nn.Conv1d(p,q,1,stride,bias=False)
    def forward(self,x):return F.silu(self.layer(x)+self.skip(x))
class Conv(nn.Module):
    def __init__(self,p):
        super().__init__()
        a=2 if p==1 else 1
        self.seq=nn.Sequential(Block(p,24,9 if p==1 else 5,a),Block(24,32,7 if p==1 else 3,a),
                Block(32,48,5,a),Block(48,48,3))
        self.out=nn.Linear(96,1)
    def forward(self,x):
        z=self.seq(x)
        return self.out(torch.cat([z.mean(-1),z.square().mean(-1)],dim=1)).flatten()

def inputs(y,eps,lam,settings=('ratio','wave','dft')):
    """Flatten the source and branch axes before calling."""
    z=y@sa.BASIS
    o={}
    if 'wave' in settings:o['wave']=y.reshape(len(y),1,-1)
    if 'dft' in settings:o['dft']=np.concatenate([z.real,z.imag],-1).transpose(0,2,1)
    if 'ratio' in settings:o['ratio']=variables(z,eps,lam)
    return o
def scaling(x,kind):
    if kind=='ratio':
        a=x.mean(0);b=x.std(0)+1.e-7
        a[:7]=0.;b[:7]=1.
    else:
        a=x.mean((0,2))[:,None];b=x.std((0,2))[:,None]+1.e-7
    return a,b
def init(kind,p,device):
    return (Ratio(p) if kind=='ratio' else Conv(p)).to(device=device,dtype=torch.float32)
def train(x,kind,law,seed,device,steps=None):
    torch.manual_seed(seed)
    g=np.random.default_rng(seed)
    d,y=ss.target(law)
    m,s=scaling(x,kind)
    X=torch.as_tensor(np.ascontiguousarray((x-m)/s),dtype=torch.float32,device=device)
    L=len(y);bs=192
    D=torch.as_tensor(d,device=device,dtype=torch.float32)
    Y=torch.as_tensor(y,device=device,dtype=torch.float32)
    assert len(X)%L==0 and bs%L==0
    z=init(kind,x.shape[1],device)
    adam=torch.optim.AdamW(z.parameters(),lr=.002 if kind=='ratio' else .0015,weight_decay=.01)
    if steps is None:steps=128 if kind=='ratio' else 640
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(adam,steps,eta_min=5.e-5)
    ids=g.integers(0,len(X)//L,size=(steps,bs//L))
    idx=torch.as_tensor((ids[:,:,None]*L+np.arange(L)).reshape(steps,bs),device=device,dtype=torch.int64)
    z.train()
    for ix in idx:
        adam.zero_grad(set_to_none=True)
        logit=z(X[ix]).reshape(-1,L)
        loss=(F.softplus(-Y*logit)*D).sum(1).mean()
        loss.backward()
        adam.step();sched.step()
    z.eval()
    return z,m,s
def predict(x,model,bs=2048):
    net,mu,sd=model
    device=next(net.parameters()).device
    vals=[]
    with torch.inference_mode():
        for i in range(0,len(x),bs):
            a=np.ascontiguousarray((x[i:i+bs]-mu)/sd)
            v=net(torch.as_tensor(a,dtype=torch.float32,device=device))
            vals.append(v.cpu().numpy().astype(float))
    return np.concatenate(vals)
def verify(device):
    g=np.random.default_rng(784000000)
    x=sa.draw(64,784000100,.06,1.,'on',view='raw')[:,0]
    d=inputs(x,.06,1.)
    q=d['ratio'];s=torch.as_tensor(q,dtype=torch.float64,device=device)
    torch.manual_seed(784000001)
    a=Ratio(s.shape[1]).to(device=device,dtype=torch.float64)
    e=abs(fixed(q)-a(s).detach().cpu().numpy()).max()
    with torch.no_grad():a.scale[-1].weight.normal_(std=.1)
    y=a(s).mean()
    da=torch.autograd.grad(y,list(a.parameters()))
    u=[torch.as_tensor(g.normal(size=t.shape),device=device) for t in da]
    def move(t):
        with torch.no_grad():
            for p,h in zip(a.parameters(),u):p.add_(t*h)
            return a(s).mean().item()
    ref=(move(1.e-6)-move(-2.e-6))/(2.e-6)
    diff=abs(ref-sum((v*w).sum().item() for v,w in zip(da,u)))
    checks=dict(direct=e,differential=diff)
    assert max(checks.values())<1.e-7
    for k,v in d.items():
        tr=train(v,k,'pair',784000000,device,steps=3)
        a=predict(v,tr);b=predict(v,tr,bs=8)
        checks[k]=abs(a-b).max()
        assert checks[k]<2.e-5
    record('scalar_network_check',checks);print(checks)
if __name__=='__main__':verify('cuda' if torch.cuda.is_available() else 'cpu')
