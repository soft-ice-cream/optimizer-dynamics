"""Matched posterior simulations conditional on a fixed history.

The history itself is a design. A new complex multivariate t observation
is sampled at each repeat, independently across bands given their phases.
"""
from rotorx_drop import *
CASES=((2,.004,'clock',1.),(2,.03,'clock',1.),(4,.004,'clock',1.),
       (4,.03,'clock',1.),(2,.03,'band',1.),(2,.03,'radial',1.),
       (2,.03,'complex',1.),(2,0.,'clock',1.),(2,.03,'clock',0.))
def gaussian_noise(rng,shape):return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2.)
def carrier(rng,n,m,q,which):
    theta=rng.normal(size=(n,1))*np.sqrt(q)
    x=char(theta)
    if which=='clock':y=char(m*theta)
    elif which=='band':y=char(m*rng.normal(size=(n,1))*np.sqrt(q))
    elif which=='radial':y=1.+m*rng.normal(size=(n,1))*np.sqrt(q)
    elif which=='complex':y=1.+m*np.sqrt(q)*gaussian_noise(rng,(n,1))
    else:raise KeyError
    return x,y
def design(rng,snr):
    v=char(rng.uniform(-np.pi,np.pi,size=S))
    u=gaussian_noise(rng,(H,S))*.35
    return u-u.mean(0,keepdims=True)+v[None,:]*snr
def sample(P0,rng,rotation):
    K,w,scale=temporal(4,.2)
    mean=w@P0
    S0=P0.conj().T@K@P0
    n=len(rotation)
    noise=gaussian_noise(rng,(n,S))@np.linalg.cholesky(S0).conj().T
    latent=rng.gamma(SHAPE,1.,size=(n,1))
    return rotation*mean+np.sqrt(scale/latent)*noise
def compute(x0,y0,xnew,ynew,m,q):
    n=len(xnew)
    def belief(a,b):
        return posterior(np.broadcast_to(a,(n,H,S)),b[:,1:],temporal(4,.2))
    x=belief(x0,xnew);y=belief(y0,ynew)
    out=dict(trend=static(y))
    for which in ('clock','band','reverse','radial','complex'):
        out[which]=mixture(y,x,m,q,which)
    for k,tag in ((m,'harmonic'),(1,'first')):
        out[tag],out['gain_'+tag]=projection(y,x,m,q,k)
    return out
def run(n=16384):
    rows=[]
    for j,(m,q,truth,snr)in enumerate(CASES):
        seed=2314000200+j
        rng=np.random.default_rng(seed)
        fixed=np.random.default_rng(2314000199)
        x0=design(fixed,snr);y0=design(fixed,1.)
        ux,uy=carrier(rng,n,m,q,truth)
        X=sample(x0,rng,ux);Y=sample(y0,rng,uy)
        scores=mixed([compute(x0,y0,X[a],Y[a],m,q)for a in parts(n,256)])
        y=Y[:,0];target=np.column_stack([unit(y),y])
        base=scores[truth]
        reference=abs(target-base)**2
        for key,p in scores.items():
            if key.startswith('gain_'):continue
            err=abs(target-p)**2
            diff=err-reference
            distance=abs(p-base)**2
            residual=diff-distance
            for t,label in enumerate(('phase','value')):
                se=residual[:,t].std(ddof=1)/np.sqrt(n)
                score=dict(case=j,m=m,q=q,law=truth,snr=snr,key=key,metric=label,n=n,seed=seed,
                    risk=err[:,t].mean(),reference=reference[:,t].mean(),delta=diff[:,t].mean(),
                    se=diff[:,t].std(ddof=1)/np.sqrt(n),distance=distance[:,t].mean(),
                    residual=residual[:,t].mean(),residual_se=se,
                    zscore=residual[:,t].mean()/se if se>1.e-12 else 0.,
                    bound=scores['gain_'+key][:,t].mean()if key in ('harmonic','first')and truth=='clock'else '')
                rows.append(score)
        print('design',j,'phase',round(reference[:,0].mean(),6),'coefficient',round(reference[:,1].mean(),6),
              'band-clk',round(np.mean(abs(target[:,0]-scores['band'][:,0])**2-abs(target[:,0]-scores['clock'][:,0])**2),6),
              'projection bound',round(scores['gain_harmonic'][:,0].mean(),6),flush=True)
    write('drop_simulation',rows)
    print('max residual z-score',max(abs(r['zscore'])for r in rows),flush=True)
if __name__=='__main__':run()
