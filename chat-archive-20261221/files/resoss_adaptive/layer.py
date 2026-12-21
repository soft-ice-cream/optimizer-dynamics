"""Coupling of a phase-covariant analytical direction and an invariant neural residual."""
from orientation import *
def enrich(h,f,v):
    u=v*h.conj()
    return np.concatenate([f,np.stack([u.real,u.imag,abs(v)**2],-1)],-1)
def scale(h,f,v):
    a=enrich(h,f,v)
    return a.mean(0),a.std(0)+1.e-8
def design_res(h,v,c,skip=True,delta=.02):
    """Loss .5 |skip V0 + c h F|^2 - Re(skip V0 + c h F) plus .5 delta c^2 |F|^2."""
    l=h.shape[1]
    d=((abs(h)**2+delta)/l)[:,:,None]
    y=h.conj()*(1.-float(skip)*v)/(l*c)
    return d,np.stack([y.real,y.imag],axis=-1)
def train(h,f,V,stats,seed,skip=True,steps=60,rows=480,c=.3,width=32,lr=.003,penalty=.1):
    n,l=h.shape
    assert rows%l==0
    z=enrich(h,f,V)
    x=(z-stats[0])/stats[1]
    d,y=design_res(h,V,c,skip)
    g=np.random.default_rng(seed)
    w=sc.init(x.shape[-1],width,2,g)
    v=[np.zeros_like(a) for a in w];u=[a.copy() for a in v]
    for j in range(steps):
        ix=g.integers(0,n,size=rows//l)
        gs=gradients(x[ix],d[ix],y[ix],w)
        step=lr*(.03+.485*(1+np.cos(np.pi*j/steps)))
        for i,q in enumerate(gs):
            v[i]=.9*v[i]+.1*q
            u[i]=.999*u[i]+.001*q*q
            w[i]*=1-.01*step
            w[i]-=step*v[i]/(1-.9**(j+1))/(np.sqrt(u[i]/(1-.999**(j+1)))+1.e-8)
    a=np.column_stack([np.ones(n*l),x.reshape(n*l,-1)])
    M=a.T@(d.reshape(-1,1)*a)/n
    b=a.T@y.reshape(-1,2)/n
    r=np.linalg.solve(M+penalty*np.eye(len(M)),b)
    return (stats,w,r,c,skip)
def predict(h,f,v,model):
    stats,w,r,c,skip=model
    z=h,enrich(h,f,v)
    return [float(skip)*v+c*forward(z,q,stats) for q in (w,r)]
def verify():
    g=np.random.default_rng(512000000)
    h=g.normal(size=(33,5))+1j*g.normal(size=(33,5))
    v=g.normal(size=(33,5))+1j*g.normal(size=(33,5))
    x=g.normal(size=(33,5,7));w=sc.init(7,8,2,g)
    out={}
    for skip in (True,False):
        c=.3
        d,y=design_res(h,v,c,skip)
        grads=gradients(x,d,y,w)
        err=[]
        for j in range(6):
            a=[g.normal(size=b.shape) for b in w]
            def loss(t):
                u=sc.forward(x.reshape(-1,7),[p+t*q for p,q in zip(w,a)])[0]
                F=(u[:,0]+1j*u[:,1]).reshape(h.shape)
                z=float(skip)*v+c*h*F
                return ((.5*abs(z)**2-z.real)/c**2+.01*abs(F)**2).mean()
            e=sum((p*q).sum() for p,q in zip(a,grads))
            err.append(abs((loss(1.e-6)-loss(-1.e-6))/2.e-6-e))
        assert max(err)<5.e-8
        out[str(skip)]=max(err)
    record('layer_check',out);print(out)
if __name__=='__main__':verify()
