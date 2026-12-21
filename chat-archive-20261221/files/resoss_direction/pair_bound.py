"""Illustrative paired paths from the oscillator. Not used for model fitting or selection."""
from data import *
from simulate import oscillator
from scipy.special import ndtr
def distances(F,Q,noise,signals):
    """Mahalanobis norms after integrating out the z process conditional on r innovations."""
    zz=[0,2];rr=[1,3]
    T=F[:,zz][:,:,zz]
    cov=Q@Q.transpose(0,2,1)
    Z=cov[:,zz][:,:,zz]
    C=cov[:,zz][:,:,rr];R=cov[:,rr][:,:,rr]
    S=Z-C@np.linalg.solve(R,C.transpose(0,2,1))
    P=np.zeros_like(S)
    state=np.zeros((len(P),2,signals.shape[2]))
    norm=np.zeros((len(P),signals.shape[2]))
    for j in range(H):
        P=T@P@T.transpose(0,2,1)+S
        state=T@state
        var=P[:,0,0]+noise**2
        innovation=signals[:,j]-state[:,0]
        norm+=innovation**2/var[:,None]
        K=P[:,:,0]/var[:,None]
        state+=K[:,:,None]*innovation[:,None,:]
        P-=K[:,:,None]*P[:,0:1,:]
    # Independently check the innovations calculation by explicit covariance matrices.
    for j in range(3):
        row=np.array([1.,0.])
        rows=[]
        for _ in range(H):
            rows.append(row)
            row=row@T[j]
        G=np.zeros((H,2*H))
        for t in range(H):G[t,:2*t+2]=np.asarray(rows[:t+1][::-1]).ravel()
        V=G@np.kron(np.eye(H),S[j])@G.T+noise[j]**2*np.eye(H)
        ref=np.sum(signals[j]*np.linalg.solve(V,signals[j]),0)
        np.testing.assert_allclose(norm[j],ref,rtol=1e-10,atol=1e-10)
    return np.sqrt(norm)
def paired(i,n=2048):
    rng=np.random.default_rng(207101+i)
    lo,hi=([.83,.83,.35,1.1],[1.17,1.17,.90,1.9]) if i else ([.92,.92,.65,.8],[1.08,1.08,.95,1.5])
    par=rng.uniform(lo,hi,size=(n,4))
    F,P,Q,R=[np.stack(g) for g in zip(*(oscillator(p,bool(i)) for p in par))]
    def mv(A,x):return np.einsum('bij,bj->bi',A,x)
    # Both branches start at the same stationary end-of-history state.
    base=mv(P,rng.normal(size=(n,4)))
    xp=base.copy();xm=base.copy()
    aux_noise=.18*par[:,3,None]*rng.normal(size=(n,H))
    meas=.12*par[:,3,None]*rng.normal(size=(n,H))
    z1,z2,r1,r2,b=np.empty((5,n,H))
    for t in range(H):
        e=rng.normal(size=(n,4))
        xp=mv(F,xp)+mv(Q,e)
        xm=mv(F,xm)+mv(R,e*np.array([1,1,-1,-1]))
        base=mv(F,base)
        z1[:,t]=xp[:,0];z2[:,t]=xm[:,0]
        r1[:,t]=xp[:,1];r2[:,t]=xm[:,1];b[:,t]=base[:,1]
    y1=r1+meas;y2=r2-meas
    a1=z1+aux_noise;a2=z2+aux_noise
    err_obs=np.max(abs(a1-a2))
    err_pair=np.max(abs(y1+y2-2*b))
    np.testing.assert_allclose(a1,a2,rtol=0,atol=1e-13)
    np.testing.assert_allclose(y1+y2,2*b,rtol=0,atol=1e-12)
    # A fixed, nonzero causal rule illustrates the cancellation for the pair.
    d=.10*np.tanh(a1)
    x1=((b+d-y1)**2-(b-y1)**2).mean(1)
    x2=((b+d-y2)**2-(b-y2)**2).mean(1)
    np.testing.assert_allclose(x1+x2,2*(d*d).mean(1),atol=1e-12,rtol=0)
    assert np.all(np.maximum(x1,x2)>0)
    audit=dict(domain=i,pairs=n,visible_max_error=err_obs,residual_sum_max_error=err_pair,
               both_no_worse=int(((x1<=0)&(x2<=0)).sum()),conditional_wrong=.5*((x1>0).mean()+(x2>0).mean()))
    rows=[]
    dist=distances(F,Q,.18*par[:,3],np.stack([r1-b,b,r1,r2],axis=2))
    for p in (0.,.001,.003,.01,.03,.1,.25,.5,1.):
        raw=2*ndtr(p*np.linalg.norm(r1-b,axis=1)/(.18*par[:,3]))-1
        linear=2*ndtr(p*np.min(dist[:,:2],axis=1))-1
        # Symmetric unknown measurement-side mixture cancels the first-order density term.
        phi=np.exp(-.5)/np.sqrt(2*np.pi)
        quadratic=4*phi*p*p*np.prod(dist[:,:2],axis=1)
        tv=np.minimum(linear,quadratic)
        change=np.minimum(1.,phi*p*p*dist[:,2:]**2).mean(1)
        radius=np.sqrt(np.log(36/.05)/(2*n)) if p else 0.
        assert np.all(tv<=raw+1e-10)
        rows.append(dict(domain=i,p=p,n=n,noise_only=raw.mean(),linear=linear.mean(),
                   mean_tv_upper=tv.mean(),mc_se=tv.std(ddof=1)/np.sqrt(n),
                   simultaneous_95_ceiling=min(1.,(tv.mean()+radius)/.9),
                   T=change.mean(),full_mc_se=(tv+change).std(ddof=1)/np.sqrt(n),
                   estimated_full_ceiling=min(1.,(tv+change).mean()/.8),
                   full_95_ceiling=min(1.,((tv+change).mean()+2*radius)/.8),
                   estimated_coverage_ceiling=min(1.,tv.mean()/.9)))
    return audit,rows
def run(save=True):
    a=[];b=[]
    for i in (0,1):
        audit,rows=paired(i);a.append(audit);b.extend(rows)
    if save:write('pair_check',a);write('pair_overlap',b)
    return a,b
if __name__=='__main__':print(run()[0])
