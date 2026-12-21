"""Neural transition with an analytic output-layer fit (variable projection).

The hidden weights are optimized by L-BFGS, the output weights and shared
scale by regularized least squares at every step. Derivatives use the envelope
theorem. The two training branches have the same inputs at inference.
"""
from common import *
from markov_response import covariance,driver
from scipy.optimize import minimize
def shape(t,x):
    u,v=(t*t).T
    w=u*v
    s=np.log1p(w/8.)
    d=(.005*w[:,None])*x
    r=.1*np.column_stack([-u*x[:,1],v*x[:,0]])
    return s,d,r
def hidden(s,h):
    a,b=h.reshape(2,-1)
    return np.tanh(s[:,None]*a+b)
def features(s,h):
    return np.column_stack([np.ones(len(s)),hidden(s,h)])
def matrix(t,h,v):
    u,w=(t*t).T
    p=u*w
    z=features(np.log1p(p/8.),h)@v.reshape(2,-1).T
    F=np.empty((len(t),2,2))
    F[:,0,0]=1.+.005*z[:,0]*p;F[:,1,1]=F[:,0,0]
    F[:,0,1]=-.1*u*z[:,1];F[:,1,0]=.1*w*z[:,1]
    return F
def estimate(s,d,r,target,noise,h,penalty,anchor,decay):
    n=len(s)
    H=features(s,h);m=H.shape[1]
    # Interleave state components in the two regression columns.
    X=np.concatenate([d[:,:,None]*H[:,None],r[:,:,None]*H[:,None]],axis=2)
    if noise is not None:X=np.concatenate([X,noise[:,:,None]],axis=2)
    X=X.reshape(2*n,-1)
    C=X.T@X
    diag=np.full(len(C),penalty)
    diag[0]=diag[m]=penalty*1.e-6
    if noise is not None:diag[-1]=0.
    C+=np.diag(diag)
    v=np.linalg.solve(C,X.T@target.ravel())
    err=(X@v).reshape(n,2)-target
    reg=diag@(v*v)
    value=.5*((err*err).sum()+reg+decay*((h-anchor)**2).sum())
    signal=v[:2*m].reshape(2,m)
    g0=(err*d).sum(1)
    g1=(err*r).sum(1)
    g=(g0[:,None]*signal[0,1:]+g1[:,None]*signal[1,1:])*(1.-H[:,1:]**2)
    grad=np.concatenate([s@g,g.sum(0)])+decay*(h-anchor)
    return value,grad,v,np.sqrt(np.mean(err**2))
def fit(data,aux=False,steps=18,width=6,passes=4,motion=-1,seed=12345,penalty=None):
    t,x,y,z=data
    g=np.random.default_rng(seed)
    a=g.uniform(.3,1.8,width)*g.choice([-1.,1.],width)
    b=g.uniform(-.8,.8,width)
    anchor=np.concatenate([a,b]);h=anchor.copy()
    s,d,r=shape(t,x)
    n=len(t)
    F=None
    rows=[]
    for k in range(passes+1):
        noise=None if F is None or not aux else driver(F,z,motion)
        # Regularization at the scale of the unexplained innovation variance.
        weight=penalty if penalty is not None else (1.e-3 if not rows else np.clip(rows[-1][1]**2,3.e-10,.01))
        decay=weight*.05
        def obj(h):return estimate(s,d,r,y-x,noise,h,weight,anchor,decay)
        # Same budget of hidden updates per fit for both objectives.
        norm=max(1.e-10,weight)
        sol=minimize(lambda q:tuple(v/norm for v in obj(q)[:2]),h,jac=True,method='L-BFGS-B',
               bounds=[(-5.,5.)]*len(h),options=dict(maxiter=steps,gtol=1.e-8,ftol=1.e-11,maxls=25))
        h=sol.x
        loss,grad,v,sd=obj(h)
        if noise is not None:scale=v[-1];v=v[:-1]
        F=matrix(t,h,v)
        rows.append([loss,sd,weight,sol.nit,sol.nfev,sol.status,np.linalg.norm(grad)])
    if not aux:
        e=y-(F@x[:,:,None])[:,:,0]
        scale=np.sqrt((e*np.linalg.solve(covariance(F),e[:,:,None])[:,:,0]).mean())
    if not np.isfinite(scale) or scale<=0.:raise ArithmeticError('Invalid fit')
    return dict(mode='mlp',coef=v,h=h,scale=scale,history=np.array(rows),motion=motion,err=np.array(rows)[:,1])
def predict(t,b):
    F=matrix(t,b['h'],b['coef'])
    return F,b['scale']**2*covariance(F)
def check():
    from markov_response import training
    from markov_bound import integrate
    rows=[]
    for n in (256,1024,10000):
        data=training(3500090000+n,n)
        t,x,y,z=data
        s,d,r=shape(t,x)
        g=np.random.default_rng(n)
        h=g.normal(size=12)
        v=g.normal(size=12)
        for use in ('obs','dc','phase'):
            aux=use!='obs'
            motion=0 if use=='dc'else -1
            if n!=10000:
                noise=z.sum(1)if aux else None
                def f(q):return estimate(s,d,r,y-x,noise,q,.01,np.zeros_like(q),.03)
                eps=3.e-5
                direct=(f(h+eps*v)[0]-f(h-eps*v)[0])/(2.*eps)
                err=abs(direct-f(h)[1]@v)
                assert err<1.e-6
            start=time.perf_counter()
            b=fit(data,aux,motion=motion)
            secs=time.perf_counter()-start
            v1=integrate(b,100,model=predict)
            F=matrix(t,b['h'],b['coef'])
            d0=(d[:,:,None]*features(s,b['h'])[:,None])@b['coef'][:7]
            d1=(r[:,:,None]*features(s,b['h'])[:,None])@b['coef'][7:]
            e=abs((F@x[:,:,None])[:,:,0]-x-d0-d1).max()
            print(n,use,round(secs,3),b['history'][:,1],b['scale'],v1['pv'],e,flush=True)
            assert e<1.e-10
            rows.append(dict(n=n,method=use,time=secs,scale=b['scale'],estimate=v1['pv'],replay=e,
                   loss=b['history'][-1,1],grad_check=err if n!=10000 else ''))
    save('markov_neural_check',rows)
if __name__=='__main__':check()
