"""Learn precision and nuisance corrections on a scalar observation-window likelihood."""
from common import *
import sideband as sb
import sensor_score as ss
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
def suff(y,eps,p=5,physical=True):
    # First five columns carry (a_independent,b_independent,a_common,b_common,log odds).
    f=sb.fetch(y,eps)
    cell=sb.grid(y,f,eps,p=p,physical=physical)
    log,a,b=cell.transpose(2,0,1)
    r=f['r'];u=f['u'];psi=f['h'];I=f['I'];s=f['speed']
    D=f['d'];ang=f['t'];v=f['v']
    q=np.column_stack([a[:,0],b[:,0],a[:,1],b[:,1],np.clip(log[:,1]-log[:,0],-14.,14.)])
    e=y@sb.basis(12)
    tail=(e*e).mean(1)/(16.*v[:,None])
    def energy(k):
        w=tail[:,k]
        return np.log1p(w.mean(1))
    def vars(x):return np.log(np.maximum(1.e-7,(x*x).mean(1)))
    dpsi=np.angle(psi[:,1:]*psi[:,:-1].conj())
    xv=np.column_stack([I,np.log(v),np.log(f['vhi']),np.log(f['old']),np.log(s),
        abs(psi.mean(1)),(psi.imag**2).mean(1),vars(dpsi),vars(ang),vars(D[:,:,::2]),
        energy(slice(0,1)),energy(slice(1,3)),energy(slice(3,5)),energy(slice(5,12)),
        q[:,4]/14.,np.log1p(b)])
    return np.column_stack([q,xv])
def batched(y,eps,p=5,physical=True,bs=768):
    return np.concatenate([suff(y[i:i+bs],eps,p,physical) for i in range(0,len(y),bs)])
def reconstruct(q):
    x,y,z,w,h=q[:,:5].T
    return np.stack([np.column_stack([h*0.,x,y]),np.column_stack([h,z,w])],axis=1)
class Adjust(nn.Module):
    def __init__(self,n,lam,eps,kind='precision',width=12):
        super().__init__()
        assert kind in ('precision','free','offset','linear','scale','simple','pure')
        self.kind=kind
        self.c=lam**2*eps/.06
        self.register_buffer('k',torch.tensor(sb.K*lam))
        self.register_buffer('log_w',torch.tensor(np.log(.5*sb.V)))
        self.register_buffer('geom',torch.tensor([1.,1.,1.,1.,3.,.5]))
        if kind=='linear':self.net=nn.Sequential(nn.Linear(n-5,6))
        elif kind=='simple':self.net=nn.Sequential(nn.Linear(n-5,6,bias=True))
        else:self.net=nn.Sequential(nn.Linear(n-5,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,6))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        a=x[:,[0,2]];b=x[:,[1,3]]
        if self.kind=='simple':raw=self.net(x[:,5:]*0.)
        else:raw=self.net(x[:,5:])
        m=torch.tanh(raw)*self.geom
        if self.kind=='offset':m=m*torch.tensor([0,0,0,0,0,1],device=x.device)
        A=m[:,:2];B=m[:,2:4] if self.kind in ('free','offset','linear','simple') else A
        if self.kind=='scale':
            A=A[:,:1];B=A
        h=x[:,4]+m[:,4]
        p=torch.stack([F.logsigmoid(-h),F.logsigmoid(h)],dim=-1)
        K=self.k
        t=(A.exp()*a)[:,:,None]*K
        u=.5*(B.exp()*b)[:,:,None]*(K*K)
        q=torch.logaddexp(t,-t)-np.log(2.)-u+self.log_w
        v=torch.logsumexp(p+torch.logsumexp(q,dim=-1),dim=-1)
        return v+(self.c*m[:,5] if self.kind in ('free','offset','linear','simple') else 0.)
def stats(x):
    m=x.mean(0);s=x.std(0)+1.e-5
    m[:5]=0.;s[:5]=1.
    return m,s
def fit(q,eps,lam,law,seed,soft=None,kind='precision',steps=140,width=12,lr=.003,ridge=.01):
    torch.manual_seed(seed)
    g=np.random.default_rng(seed)
    d,t=ss.target(law)
    n=len(q);L=len(d)
    assert n%L==0
    if soft is None:soft=np.broadcast_to(.5*(t+1.),(n//L,L))
    net=Adjust(q.shape[1],lam,eps,kind,width).to(dtype=torch.float64)
    m,s=stats(q)
    if kind=='simple':lr*=3
    adam=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=ridge)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(adam,steps,eta_min=lr*.03)
    x=torch.tensor((q-m)/s)
    y=torch.tensor(soft.copy())
    w=torch.tensor(d)
    ids=torch.tensor(g.integers(0,n//L,size=(steps,384//L)))
    z=x.reshape(n//L,L,-1)
    for idx in ids:
        adam.zero_grad(set_to_none=True)
        v=net(z[idx].reshape(-1,x.shape[1])).reshape(-1,L)
        loss=((F.softplus(v)-y[idx]*v)*w).sum(1).mean()
        loss.backward()
        adam.step();sch.step()
    net.eval()
    return net,m,s
def predict(q,model):
    z,m,s=model
    with torch.inference_mode():
        return z(torch.tensor((q-m)/s)).numpy()
def export(model):
    z,m,s=model
    weights={k:v.detach().cpu().numpy() for k,v in z.state_dict().items()}
    return dict(mu=m,sd=s,kind=z.kind,c=z.c,**weights)
def np_predict(q,params):
    # Independent NumPy inference, including the scale and branch normalization.
    x=(q-params['mu'])/params['sd']
    kind=str(params['kind'])
    f=x[:,5:]
    if kind=='simple':f=f*0.
    for j in (0,2,4):
        p='net.'+str(j)
        f=f@params[p+'.weight'].T+params[p+'.bias']
        if p=='net.0' and 'net.2.weight' not in params:break
        if j<4:f=np.tanh(f)
    m=np.tanh(f)*params['geom']
    if kind=='offset':m[:,:5]=0.
    A=m[:,:2];B=m[:,2:4] if kind in ('free','offset','linear','simple') else A
    if kind=='scale':A=A[:,:1];B=A
    h=x[:,4]+m[:,4]
    L=sb.score(np.stack([np.column_stack([np.zeros(len(x)),x[:,0]*np.exp(A[:,0]),x[:,1]*np.exp(B[:,0])]),
                          np.column_stack([h,x[:,2]*np.exp(A[:,-1]),x[:,3]*np.exp(B[:,-1])])],axis=1),
               params['k'][0]/sb.K[0])
    if kind in ('free','offset','linear','simple'):L+=params['c']*m[:,5]
    return L
def verify():
    torch.set_num_threads(1)
    eps=.06;lam=.5
    y=ss.generate(940010000,eps,lam,'triple',768).reshape(-1,12,16)
    f=sb.fetch(y,eps)
    G=sb.grid(y,f,eps,p=5,physical=True)
    G[:,1,0]=G[:,0,0]+np.clip(G[:,1,0]-G[:,0,0],-14.,14.)
    score=sb.score(G,lam)
    q=suff(y,eps)
    e=dict(analytic=0.,trained=0.,deriv=0.)
    for k in ('precision','scale','simple','linear','free','offset'):
        z=Adjust(q.shape[1],lam,eps,k).double()
        m,s=stats(q)
        e['analytic']=max(e['analytic'],abs(predict(q,(z,m,s))-score).max())
        model=fit(q,eps,lam,'triple',940020000,kind=k,steps=5)
        e['trained']=max(e['trained'],abs(predict(q,model)-np_predict(q,export(model))).max())
        z,m,s=model
        X=torch.tensor((q-m)/s)
        v=z(X).square().mean()
        d=torch.autograd.grad(v,tuple(z.parameters()))
        u=[torch.randn_like(x) for x in d]
        def move(amount):
            with torch.no_grad():
                for a,b in zip(z.parameters(),u):a.add_(amount*b)
                return z(X).square().mean().item()
        err=abs((move(1.e-6)-move(-2.e-6))/(2.e-6)-sum((a*b).sum().item()for a,b in zip(u,d)))
        e['deriv']=max(e['deriv'],err)
    print(e,flush=True);assert max(e.values())<1.e-7
    record('side_learning_check',e)
if __name__=='__main__':verify()
