"""Matched shallow networks using three sufficient training moments for the original affine query."""
from angles import *
from systems import arrays,GRID
from scipy.special import expit
def transform(past,y):
    """No future value enters the features. y holds training moments only."""
    u,v=unit(past[:,-1]).T
    q=np.stack([u.conj()**2,v.conj(),u**2*v.conj()],1)
    return y*q[:,None]
def collect(tag,mode,n,base,do_hist=False):
    pieces=[]
    for b in range(0,n,512):
        seed=base+b//512*100
        size=min(n-b,512)
        if mode in ('raw','step','anti'):
            eps,stress=CASES[tag]
            x,y=levels.sample(size,seed,stress,mode,eps=eps)
        else:
            x,y=arrays(size,seed,tag,mode)
        d=stats(x)
        if do_hist:d['hist']=encode(x,np.ones((len(x),4),complex))['hist'].astype(float)
        pieces.append(dict(**d,label=transform(x,y)))
    return {k:np.concatenate([r[k] for r in pieces]) for k in pieces[0]}
def center(x,weight=None):
    m=np.average(x,0,weights=weight)
    sd=np.sqrt(np.average((x-m)**2,0,weights=weight))
    return m,np.maximum(sd,1.e-6)
def norm(x,ms):
    return np.clip((x-ms[0])/ms[1],-6.,6.)
def unit_ball(y):
    z=y.reshape(len(y),4,2,2)
    u=z/np.sqrt(1.+(z*z).sum(-1,keepdims=True))
    return (u[...,0]+1j*u[...,1]).transpose(2,0,1)
def make(d,seed,width=48):
    rng=np.random.default_rng(seed)
    out=[]
    for j,(n,m) in enumerate(((d,width),(width,width),(width,16))):
        a=(.35 if j==2 else 1.3)
        out.extend([rng.standard_normal((n,m))*a/np.sqrt(n),np.zeros(m)])
    return out
def run_net(x,w):
    a=x@w[0]+w[1]
    u=a*expit(a)
    b=u@w[2]+w[3]
    v=b*expit(b)
    return v@w[4]+w[5],(a,u,b,v)
def obj(y,m):
    d,g=unit_ball(y)
    A,B,C=m.transpose(2,0,1)
    return 1.+abs(d)**2+abs(g)**2+2*(d.conj()*(g*A-B)-g.conj()*C).real
def grad(x,m,w,weight=None,scale=1.):
    y,(a,u,b,v)=run_net(x,w)
    d,g=unit_ball(y)
    A,B,C=m.transpose(2,0,1)
    z=y.reshape(len(y),4,2,2)
    err=np.stack([scale*d+g*A-B,scale*g+d*A.conj()-C],-1)
    dy=(.5/len(z))*np.stack([err.real,err.imag],-1)
    if weight is not None:dy*=weight[:,None,None,None]
    den=1.+(z*z).sum(-1,keepdims=True)
    l=((dy-z*(z*dy).sum(-1,keepdims=True)/den)/np.sqrt(den)).reshape(len(z),16)
    out=[v.T@l,l.sum(0)]
    l=(l@w[4].T)*((1.-v)*expit(b)+v)
    out[:0]=[u.T@l,l.sum(0)]
    l=(l@w[2].T)*((1.-u)*expit(a)+u)
    out[:0]=[x.T@l,l.sum(0)]
    return out
def train(x,m,steps,seed,batch=256,width=48,weight=None,lr=.004,initial=None,ms=None):
    if ms is None:ms=center(x,weight)
    x=norm(x,ms)
    w=make(x.shape[1],seed,width) if initial is None else [a.copy() for a in initial]
    v=[np.zeros_like(a) for a in w];r=[a.copy() for a in v]
    rng=np.random.default_rng(seed+1)
    for j in range(steps):
        ix=rng.integers(0,len(x),size=min(batch,len(x))) if weight is None else rng.choice(len(x),size=batch,p=weight/weight.sum())
        gs=grad(x[ix],m[ix],w)
        step=lr*(.04+.48*(1+np.cos(np.pi*j/steps)))
        for i,g in enumerate(gs):
            v[i]=.9*v[i]+.1*g
            r[i]=.999*r[i]+.001*g*g
            w[i]*=(1-.01*step)
            w[i]-=step*v[i]/(1.-.9**(j+1))/(np.sqrt(r[i]/(1.-.999**(j+1)))+1.e-8)
    assert all(np.isfinite(a).all() for a in w)
    return ms,w
def predict(x,model):
    ms,w=model
    return run_net(norm(x,ms),w)[0]
def direct(y,m):
    d,g=unit_ball(y);a,b,c=m.transpose(2,0,1)
    assert abs(a.conj()*b-c).max()<1.e-11
    return abs(d+g*a-b)**2
def check_net():
    trainset=collect('std','raw',192,30002000,True)
    x=fixed(trainset,'physics');m=trainset['label']
    x=norm(x,center(x))
    w=make(x.shape[1],30002100)
    weight=np.linspace(.5,1.5,len(m))
    y=run_net(x,w)[0]
    eq=abs(obj(y,m)-direct(y,m)).max()
    rng=np.random.default_rng(30002200)
    gs=grad(x,m,w,weight)
    errors=[]
    for j in range(12):
        v=[rng.normal(size=z.shape) for z in w]
        def evaluate(t):return np.average(obj(run_net(x,[a+t*b for a,b in zip(w,v)])[0],m).mean(1),weights=weight)
        fd=(evaluate(1.e-6)-evaluate(-1.e-6))/(2.e-6)
        errors.append(abs(fd-sum((a*b).sum() for a,b in zip(gs,v))))
    assert eq<1.e-12 and max(errors)<5.e-8
    record('angle_net_check',dict(direct_loss=eq,gradient=max(errors),params=sum(a.size for a in w)))
    print(eq,max(errors),sum(a.size for a in w))
if __name__=='__main__':check_net()
