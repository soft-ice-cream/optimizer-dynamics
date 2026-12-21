"""Finite latent clock mixture. Exact mass of every rounding cell.

A fixed resolution is part of the deployed predictor. The second grid
doubles it without discarding any angular nodes. The training labels use
the fine physical simulator, then round its terminal clock for the head.
"""
from gate_experts import *
from scipy.special import ndtr
STEPS=320
LIMIT=9.
def categories(d,steps=STEPS):
    if steps<0:raise ValueError('negative number of intervals')
    if d.nu==0. or steps==0:return np.array([0.]),np.array([0.])
    x=np.linspace(-LIMIT,LIMIT,steps+1)
    u=(x[:-1]+x[1:])*.5
    a=np.r_[-np.inf,u];b=np.r_[u,np.inf]
    p=np.where(a>0.,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a))
    if abs(p.sum()-1.)>1.e-13 or p.min()<=0:raise ArithmeticError('clock mass')
    return x*clock_std(d),np.log(p)
def snap(lam,d,steps=STEPS):
    if d.nu==0. or steps==0:return np.zeros_like(lam)
    x,q=categories(d,steps)
    i=np.clip(np.floor((lam/clock_std(d)+LIMIT)*(steps/(2.*LIMIT))+.5).astype(int),0,steps)
    return x[i]
def physical_features(z,t,d,base_K=None):
    # Zero common clock, full physical microsteps. No averaging or slow response.
    empty=replace(d,nu=0.)
    n=len(z)
    E,V,B=base_state(z,t,empty,np.zeros(n))
    W,b,l=geometry(V,B)
    if base_K is None:base_K=micro(z,t,d,bridge=False)[1]
    h=tensor_score(tens(W,base_K))
    y=physical(z,t,np.zeros((n,d.K,2,S)),np.zeros((n,d.K,S)),empty,False)
    p=abs(y['end'])*sqrt(2.)
    amp=y['peak']
    # Reuse polar input features and augment with the same number of statistics.
    a=feature(z,t,d)
    return np.column_stack([a,stack(z),t,d.heat*np.ones(n),d.tau*np.ones(n),clock_std(d)*np.ones(n),
         d.m*np.ones(n),np.ones(n)/d.K,p,np.log1p(amp),np.minimum(amp,6.),np.maximum(amp-2.4,0.),
         np.log1p(h),np.log1p(30.*h),np.log1p(inner(b,b)),l,np.log1p(np.trace(V,axis1=1,axis2=2))])
def block(z,t,d,Y,size=STEPS,twice=True):
    _,K,X=slow_features(z,t,d)
    k0=micro(z,t,d,bridge=False)[1]
    out=dict(X=X,Xphysical=physical_features(z,t,d,k0))
    phi,logp=categories(d,size)
    lam,logq=categories(d,2*size)if twice else (phi,logp)
    m=len(lam)
    i=np.repeat(np.arange(len(z)),m)
    u=np.tile(lam,len(z))
    E,V,B=base_state(z[i],t[i],d,u)
    W,v,L=geometry(V,B)
    y=stack(unstack(Y[i])*phasor(-u[:,None]*d.freq))
    x=mv(W,y-E)
    for key,U in zip(TENSORS,(K[i],k0[i],None)):
        if U is None:
            V0,U=micro(z[i],t[i],d,u)
            if np.max(abs(V-V0))>1.e-5:raise ArithmeticError('conditional covariance')
        b=scores(x[:,None],v,tens(W,U))[:,0]
        f=(b+L[:,None]).reshape(len(z),m,-1)
        g=f[:,::2] if twice else f
        out[key]=logsumexp(g+logp[None,:,None],axis=1)
        if twice:out['fine_'+key]=logsumexp(f+logq[None,:,None],axis=1)
    return out
def forecast(z,t,d,Y,size=STEPS,twice=True):
    batch=16 if d.nu else 512
    return join([block(z[i:i+batch],t[i:i+batch],d,Y[i:i+batch],size,twice)
                 for i in range(0,len(z),batch)])
def check():
    from gate_fit import SPEC as spec
    rows=[]
    for i,k in enumerate(('I','K','M','N','O')):
        s=3977000000+i*10000;d=spec[k]
        data=holdout(d,s,16)
        z,t,Y=data['z'],data['t'],data['end'][:,0]
        a=forecast(z,t,d,Y)
        b=forecast(z,t,d,Y,size=2*STEPS,twice=False)
        same=max(abs(b[q]-a['fine_'+q]).max()for q in TENSORS)
        assert same<1.e-9 and a['X'].shape==a['Xphysical'].shape
        p,l=categories(d)
        agg=abs(np.exp(l).sum()-1.)
        if d.nu:
            w=np.random.default_rng(s+400).normal(size=4000)*clock_std(d)
            v=snap(w,d)
            e=abs(v-p[np.argmin(abs(p[None]-w[:,None]),axis=1)]).max()
            agg=max(agg,e)
        q=sample(d,512,s,extra=True,rounding=STEPS)
        assert q['X'].shape==q['Xphysical'].shape
        assert np.array_equal(q['Xphysical'],physical_features(*conditions(512,s),d))
        assert agg<1.e-10
        row=dict(group=k,duplicate=same,prior=agg,shift=max(abs(a[q]-b[q]).max()for q in TENSORS))
        print(row,flush=True);rows.append(row)
    save('gate_discrete_check',rows)
if __name__=='__main__':check()
