"""A small end-to-end residual network with exact linear control of its score."""
from leaveone import *
def out(x,w):
    return np.stack(ann.unit_ball(ann.run_net(x,w)[0]),-1)
def batch_grad(x,y,f,v,w,alpha):
    if alpha==0:return ann.grad(x,y,w)
    n=len(x)
    ex=np.zeros_like(y);ex[:,:,1:]=-alpha*v
    a=np.concatenate([x,f])
    m=np.concatenate([y,ex])
    g=ann.grad(a,m,w,scale=np.repeat([1.,0.],n)[:,None])
    return [2.*u for u in g]
def train_net(z,ms,seed,steps=150,batch=256,alpha=.85,width=48,lr=.0015,zero=True):
    x=ann.norm(z['x'],ms);m=coef_y(z)
    if alpha:
        f=ann.norm(z['f'],ms);e=z['v']
    w=ann.make(x.shape[1],seed,width)
    if zero:w[4]*=0.
    v=[np.zeros_like(a) for a in w];r=[a.copy() for a in v]
    rng=np.random.default_rng(seed+1)
    for j in range(steps):
        ix=rng.integers(0,len(x),size=min(batch,len(x)))
        gs=batch_grad(x[ix],m[ix],f[ix] if alpha else None,e[ix] if alpha else None,w,alpha)
        step=lr*(.04+.48*(1+np.cos(np.pi*j/steps)))
        for i,g in enumerate(gs):
            v[i]=.9*v[i]+.1*g
            r[i]=.999*r[i]+.001*g*g
            w[i]*=(1.-.01*step)
            w[i]-=step*v[i]/(1.-.9**(j+1))/(np.sqrt(r[i]/(1.-.999**(j+1)))+1.e-8)
    assert all(np.isfinite(a).all() for a in w)
    return w
def check_net():
    z=dataset(100,31310000,'std','step')
    ms=scales()
    x=ann.norm(z['x'],ms);f=ann.norm(z['f'],ms)
    w=ann.make(x.shape[1],31311000)
    alpha=.85
    gs=batch_grad(x,coef_y(z),f,z['v'],w,alpha)
    rng=np.random.default_rng(31312000)
    err=[]
    for j in range(12):
        v=[rng.normal(size=a.shape) for a in w]
        def obj(t):
            par=[a+t*b for a,b in zip(w,v)]
            return (loss(z['base']+out(x,par),z['y'])+2*alpha*lin(out(f,par),z['v'])).mean()
        fd=(obj(1.e-6)-obj(-1.e-6))/(2.e-6)
        err.append(abs(fd-sum((a*b).sum() for a,b in zip(gs,v))))
    assert max(err)<1.e-8
    record('residual_net_check',dict(max_error=max(err),directions=len(err)))
    print('residual gradient',max(err))
if __name__=='__main__':check_net()
