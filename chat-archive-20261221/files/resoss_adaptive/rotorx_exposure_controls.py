"""Same-measurement controls using detrended angular velocities."""
from rotorx_exposure_net import *
from rotorx_improper_check import explicit

@lru_cache(None)
def difference_kernel(h):
    n=h-1
    D=np.diff(np.eye(h),axis=0)
    I=np.eye(n)
    C=I-np.ones_like(I)/n
    B=C@(D@D.T)@C
    K=np.stack([C,B])
    Q=K.reshape(2,-1)
    W=np.linalg.solve(Q@Q.T,Q).reshape(2,n,n)[0]
    if abs(W.sum(0)).max()>1.e-10 or abs(np.trace(W)-1.)>1.e-10 or abs(np.trace(D.T@W@D))>1.e-10:
        raise ArithmeticError('velocity estimator')
    return W,C/(n-1)
def extra(x,y,m):
    n,h,p=x.shape
    def record(x):
        z=np.sum(x[:,1:]*x[:,:-1].conj(),axis=2)
        a=np.angle(z*unit(z.mean(1,keepdims=True)).conj())
        return a,np.mean(np.sum(abs(x)**2,axis=-1),axis=1)
    a,s=record(x);b,t=record(y)
    W,B=difference_kernel(h)
    apply=lambda a,b,W:np.sum((a@W)*b,axis=1)
    c=apply(a,b,W)
    v=apply(a,a,W);w=apply(b,b,W)
    u=apply(a,a,B);z=apply(b,b,B)
    power=s*t
    def coherence(x,r):
        return abs(np.sum(x[:,r:]*x[:,:-r].conj(),axis=2).mean(1))
    matched=coherence(x,2*m)*coherence(y,2)
    raw=explicit(x,y,m,(0.,0.))
    def direct(x,y):
        # No colored-noise correction. Use all lag pairs in each overlap bin.
        g=np.sum(x[:,m:]*x[:,:-m].conj(),axis=2)
        f=np.sum(y[:,1:]*y[:,:-1].conj(),axis=2)
        i=np.arange(h-m)[:,None]
        j=np.arange(h-1)[None,:]
        sel=(j>=i)&(j<i+m)
        W=sel/sel.sum()-(~sel)/(~sel).sum()
        return np.sum((g@W)*f.conj(),axis=1).real
    return dict(ma=c*power,ma_v=v,ma_w=w,vv=u,ww=z,matched=matched,
                raw_quartet=raw,lag_cov=direct(x,y))
DIAG=('ma_v','ma_w','vv','ww','matched')
def calibrations(b,m):
    def pos(x):return np.maximum(x,.1*max(1.e-12,x.mean()))
    power=pos(b['both'])
    out={}
    for method,v,w in (('naive',b['vv'],b['ww']),('ma',b['ma_v'],b['ma_w'])):
        v=np.clip(v,0.,.95);w=np.clip(w,0.,.95)
        L=np.minimum(.8,.5*(m*v+w))
        for k in ('velocity_power','velocity_coherent','ma'):
            z=b[k]
            if k.endswith('coherent'):
                z=z*np.exp(.5*(v+w))
                A=pos(b['xy'])*np.exp(.5*(v+w))
            else:A=power
            out[k+'_'+method]=A*np.exp(-2.*L)*np.expm1(np.clip(z/A,-.6,.6))
        out['lag_cov_'+method]=b['lag_cov']*np.exp(-L)
    for k in ('velocity_power','velocity_coherent','ma'):
        z=b[k]
        A=pos(b['xy']if k.endswith('coherent')else b['both'])
        out[k+'_match']=pos(b['matched'])*np.expm1(np.clip(z/A,-.6,.6))
    return out
def exact_transform(a,m,q,sign,u,mode):
    # Population values of moment outputs at deterministic u. Neither
    # the learning routines nor the physical weights use these values.
    first,second,v,w,c,_=model.action(u,q,m,sign)
    L=.5*(m*v+w)
    A=first*second
    G=A*np.exp(-2.*L)
    out={}
    keys={}
    for r,b,d,k in kernels(m,H,mode):
        if k!='balanced':continue
        x=(np.exp(b*c)-np.exp(d*c))/(b-d)
        key=f's{r}_{b}{d}'
        out[key]=A*np.exp(-r*L)*x
        keys[key]=response([(r,b,d,'balanced')],[1.])
    truth=G*np.expm1(c)
    return out,keys,L,G,truth
def checks():
    rng=np.random.default_rng(2316996100)
    rows=[]
    for m in (2,3,4):
        W,B=difference_kernel(H)
        u=rng.uniform(-1.,1.,128)
        for q in (.1,.01,.001):
            v,meta,L,G,truth=exact_transform(None,m,q,1,u,'frame')
            err=0.;slope=0.
            for k,z in v.items():
                # Verify the polynomial relation without clipping.
                c=1.+truth/G
                E=np.exp((2.-np.arange(6)[None,:])*L[:,None])@meta[k]
                a=truth*np.polynomial.polynomial.polyval(c,E.T,tensor=False)
                err=max(err,abs(a-z).max())
                approximate=invert(z,meta[k],L,G)
                slope=max(slope,abs(approximate-truth).max())
            if err>1.e-12:raise ArithmeticError('polynomial')
            rows.append(dict(m=m,q=q,labels=len(v),exact=err,iteration_error=slope,
                          ma_trace=np.trace(W),ordinary_trace=np.trace(B)))
        print(m,rows[-1],flush=True)
    write('exposure_identity',rows)
if __name__=='__main__':checks()
