"""Learn one observable per mode from the slow action exchange, using averaged paths only."""
from common import *
from systems import params,noise,low_independent,low_path
from unlabeled import CLOCK,SLOPE,make_group
from scipy.special import ndtri
from scipy.stats import rankdata

# sum_{j=0}^{11} w_j I_j = sum_{t=1}^{11} B_t (I_t-I_{t-1})
B=np.cumsum(SLOPE[::-1])[::-1][1:]
TRAP=.5*(np.r_[B,0.]+np.r_[0.,B])
def training(n,seed,eps=.06,stress=False,method='avg'):
    p=params(n,seed,stress)
    p['nonlinear'][:]=True
    p['kappa']=np.random.default_rng(seed+8).uniform(.28,.96,n)*np.random.default_rng(seed+9).choice([-1.,1.],n)
    z=low_path(p,*low_independent(p,seed+1,eps),eps,method)
    x=z+noise(p,seed+2,12)
    a,b=z.transpose(2,0,1)
    J=p['kappa'][:,None]*(a.conj()**2*b).imag/np.sqrt(2.)
    g=J@TRAP
    clean=np.einsum('ijk,j->ik',abs(z)**2,SLOPE)
    # j=1 should decode -1/2 of its slope, j=2 should decode its own slope
    clean*=np.array([-.5,1.])
    return abs(x)**2,dict(flow=g,one=J[:,0],last=J[:,-1],self_clean=clean,cross_clean=clean[:,::-1],
        # A mismatched harmonic as a negative control; same scale and same path conditioning.
        wrong=(p['kappa'][:,None]*(a**2*b).imag)@TRAP,
        kappa=p['kappa'])
def measured(n,seed,stress,on,eps=.06):
    assert n%512==0
    return np.concatenate([abs(make_group(512,seed+100*j,stress,on,eps)[0])**2 for j in range(n//512)])
def design(I,extra):
    if not extra:return I
    centered=I-I.mean(1,keepdims=True)
    d=np.diff(I)
    return np.column_stack([I,centered,I@SLOPE,I.mean(1),np.log(.001+(d*d).mean(1)),
        np.log(.001+(centered*centered).mean(1)),np.sqrt(I)@SLOPE])
def inputs(I,extra):
    return np.stack([design(I,extra),design(I[:,::-1],extra)],1)
def weights(d,h,g):
    return [g.normal(scale=1/np.sqrt(d),size=(d,h)),np.zeros(h),
        g.normal(scale=1/np.sqrt(h),size=(h,h)),np.zeros(h),
        g.normal(scale=.5/np.sqrt(h),size=(h,1)),np.zeros(1)]
def forward(w,x,odd):
    u=x if odd else x[:,:1]
    a=u.reshape(-1,u.shape[-1])
    b=np.tanh(a@w[0]+w[1]);c=np.tanh(b@w[2]+w[3])
    v=c@w[4]+w[5]
    out=.5*(v[::2,0]-v[1::2,0]) if odd else v[:,0]
    return out,(a,b,c)
def grad(w,stack,e,odd):
    a,b,c=stack
    if odd:e=np.stack([.5*e,-.5*e],axis=1)
    t=e.reshape(-1,1)
    j=(t@w[4].T)*(1.-c*c);k=(j@w[2].T)*(1.-b*b)
    return [a.T@k,k.sum(0),b.T@j,j.sum(0),c.T@t,t.sum(0)]
def objective(u,v,y,kind):
    n=len(u)
    if kind=='cca':
        u=u-u.mean();v=v-v.mean()
        den=(inner(u,u)+n*1.e-4,inner(v,v)+n*1.e-4)
        d=np.sqrt(den[0]*den[1])
        c=inner(u,v)/d
        return -c,(u*(c/den[0])-v/d,v*(c/den[1])-u/d)
    e=u-y[:,0];f=v-y[:,1]
    return .5*((e*e).mean()+(f*f).mean()),(e/n,f/n)
def standard(t):
    return (t-t.mean(0))/(t.std(0)+1.e-12)
def target(I,data,kind):
    if kind=='cca':return None
    if kind=='cross':
        v=np.einsum('ijk,j->ik',I,SLOPE)*np.array([-1.,1.])
        return standard(v[:,::-1])
    v=standard(data[kind])
    return np.repeat(v[:,None],2,axis=1) if v.ndim==1 else v
def train(I,data,kind,seed,odd=True,extra=True,h=24,steps=750,batch=512,lr=.0035):
    # No cross-mode information enters forward at inference, including normalisation.
    g=np.random.default_rng(seed)
    x=[inputs(I[:,:,j],extra) for j in range(2)]
    scale=[(u.mean((0,1)),u.std((0,1))+1.e-8) for u in x]
    x=[(u-m)/s for u,(m,s) in zip(x,scale)]
    w=[weights(u.shape[-1],h,g) for u in x]
    y=target(I,data,kind)
    par=w[0]+w[1]
    a=[np.zeros_like(k) for k in par]
    b=[np.zeros_like(k) for k in par]
    for j in range(steps):
        ix=g.integers(0,len(I),size=batch)
        (u,tu),(v,tv)=[forward(t,z[ix],odd) for t,z in zip(w,x)]
        value,e=objective(u,v,None if y is None else y[ix],kind)
        gs=grad(w[0],tu,e[0],odd)+grad(w[1],tv,e[1],odd)
        step=lr*(.05+.475*(1+np.cos(np.pi*j/steps)))
        for i,q in enumerate(gs):
            a[i]=.9*a[i]+.1*q
            b[i]=.999*b[i]+.001*q*q
            par[i]*=1-.01*step
            par[i]-=step*a[i]/(1-.9**(j+1))/(np.sqrt(b[i]/(1-.999**(j+1)))+1.e-8)
    assert all(np.isfinite(k).all() for k in par)
    return dict(w=w,scale=scale,odd=odd,extra=extra,kind=kind,seed=seed)
def predict(model,I):
    out=[]
    for j in range(2):
        w=model['w'][j];m,s=model['scale'][j]
        x=inputs(I[:,:,j],model['extra'])
        out.append(forward(w,(x-m)/s,model['odd'])[0])
    return np.column_stack(out)
def linear_cca(I,odd):
    n=len(I)
    m=I.mean(0)
    u=I-m
    if odd:u=(u-u[:,::-1,:])*.5
    x,y=u.transpose(2,0,1)
    r=[]
    for z in (x,y):
        v,q=np.linalg.eigh(z.T@z/n)
        r.append((q/np.sqrt(v+1.e-4))@q.T)
    a,_,b=np.linalg.svd(r[0]@(x.T@y/n)@r[1])
    w=np.column_stack([r[0]@a[:,0],r[1]@b[0]])
    if odd:w=(w-w[::-1])*.5
    return w
def basic(I):
    def slope(x):return np.einsum('ijk,j->ik',x,SLOPE)*np.array([-1.,1.])
    v=slope(I)
    scale=I.mean(1)+1.e-6
    rough=(np.diff(I,axis=1)**2).mean(1)
    m=I-I.mean(1,keepdims=True)
    return dict(slope=v,endpoint=(I[:,-1]-I[:,0])*np.array([-1.,1.]),radius=slope(np.sqrt(I)),
        log=slope(np.log(I+1.e-8)),weighted=v*np.column_stack([scale[:,0],np.ones(len(v))]),
        clip=np.tanh(v/.04),rnoise=v/np.sqrt(.02+rough),
        wnoise=v*np.column_stack([scale[:,0],np.ones(len(v))])/np.sqrt(.03+rough),
        corr=m*np.array([-1.,1.])/np.sqrt(1.e-15+(m*m).sum(1,keepdims=True)))
def check():
    I,data=training(800,50000000)
    assert abs(TRAP.sum()-1)<1e-12 and abs(B.sum()-1)<1e-12
    assert abs(I[:,:,1]@SLOPE-np.diff(I[:,:,1])@B).max()<1.e-13
    errors=[]
    g=np.random.default_rng(50000008)
    for kind in ('flow','cca','cross'):
        for odd in (True,False):
            model=train(I,data,kind,50000009,steps=2,odd=odd)
            if odd:errors.append(abs(predict(model,I)+predict(model,I[:,::-1])).max())
            changed=I.copy();changed[:,:,0]=changed[::-1,:,0]
            errors.append(abs(predict(model,I)[:,1]-predict(model,changed)[:,1]).max())
            x=[(inputs(I[:,:,k],True)-m)/s for k,(m,s) in enumerate(model['scale'])]
            u,v=[forward(w,a,odd) for w,a in zip(model['w'],x)]
            y=target(I,data,kind)
            _,e=objective(u[0],v[0],y,kind)
            gs=[grad(w,a[1],b,odd) for w,a,b in zip(model['w'],(u,v),e)]
            for j in range(3):
                d=[[g.normal(size=k.shape)*.1 for k in w] for w in model['w']]
                def fn(t):
                    pred=[forward([p+t*q for p,q in zip(w,z)],a,odd)[0] for w,z,a in zip(model['w'],d,x)]
                    return objective(*pred,y,kind)[0]
                num=(fn(1.e-6)-fn(-1.e-6))/(2.e-6)
                ana=sum((p*q).sum() for a,b in zip(gs,d) for p,q in zip(a,b))
                errors.append(abs(num-ana))
    assert max(errors)<1.e-7
    print(max(errors))
    record('exchange_check',dict(error=max(errors),n=len(errors),weights=TRAP))
if __name__=='__main__':check()
