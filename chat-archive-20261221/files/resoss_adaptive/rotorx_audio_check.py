"""Joint winding lattice checks and physically matched synthetic risk comparisons."""
from rotorx_audio_filter import *
def joint(r,ref,R,Rf,D,S,gaps,turns=4):
    """Direct conditional mean given all wrapped differences to the first frame."""
    n=len(r);t=np.arange(1,n)
    T=n-1+np.array(gaps,dtype=float)
    c0=R[0]+D*np.minimum(t[:,None],t)+S*np.outer(t,t)+np.diag(R[1:])
    cross=R[0]+D*t[:,None]+S*np.outer(t,T)
    variance=R[0]+D*T+S*T*T+Rf
    a=np.linalg.solve(c0,cross)
    v=variance-np.sum(cross*a,axis=0)
    assert v.min()>0.
    phases=np.angle(r[1:]*r[0].conj())
    index=np.indices((2*turns+1,)*(n-1)).reshape(n-1,-1).T-turns
    real=phases+TAU*index
    logp=-.5*np.sum(real*(np.linalg.solve(c0,real.T).T),axis=1)
    expected=softmax(logp)@char(real@a)
    return ref*r[0]*np.exp(-.5*v)*expected
def verify():
    rng=np.random.default_rng(2310000100)
    n=24;rows=[]
    for length in (2,3,4,5):
        r=char(rng.uniform(-np.pi,np.pi,size=(n,length)))
        f=char(rng.uniform(-np.pi,np.pi,size=(n,4)))
        for D,S,v in ((0.,0.,.0025),(.05,.02,.15),(.35,.1,1.5)):
            R=rng.uniform(.5,1.5,size=r.shape)*v
            Rf=rng.uniform(.5,1.5,size=f.shape)*v
            direct=np.stack([joint(r[i],f[i],R[i],Rf[i],D,S,HORIZONS)for i in range(n)])
            for beam in (1,8,128):
                z,_,limit=posterior(r,f,R,Rf,D,S,beam)
                err=abs(z-direct)
                rows.append(dict(n=n,length=length,D=D,S=S,v=v,beam=beam,rms=np.sqrt(np.mean(err**2)),
                        maximum=err.max(),bound=limit.max(),violation=np.max(err-limit)))
    print('lattice vs branches',max(r['violation']for r in rows),flush=True)
    if max(r['violation']for r in rows)>1.e-7:raise ArithmeticError(max(rows,key=lambda r:r['violation']))
    write('audio_lattice',rows)
def invariance():
    rng=np.random.default_rng(2310000101)
    rows=[]
    for m in (2,3,4):
        h=char(rng.uniform(-np.pi,np.pi,size=(18,H,2)))*rng.lognormal(size=(18,H,2))
        x=char(rng.uniform(-np.pi,np.pi,size=(18,4)))*rng.lognormal(size=(18,4))
        h[0]=0.;h[1,:5,0]=0.;h[2,-4:,1]=0.;x[3,0]=0.
        a=char(rng.uniform(-np.pi,np.pi,size=(18,H)))
        b=char(rng.uniform(-np.pi,np.pi,size=(18,4)))
        u=h*np.stack([a,a**m],axis=2)
        basic=estimates(h,x,m)[0]
        changed=estimates(u,x*b,m)[0]
        extra=x.copy();extra[:,1:]*=char(1.7)*.002
        altered=estimates(h,extra,m)[0]
        for k in basic:
            factor=b**m if basic[k].ndim==2 else (b**m)[...,None]
            err=abs(changed[k]-basic[k]*factor).max()
            leak=abs(altered[k][:,0]-basic[k][:,0]).max()
            rows.append(dict(m=m,key=k,rotation=err,leak=leak))
    print('invariance checks',max(r['rotation']for r in rows),max(r['leak']for r in rows),flush=True)
    if max(max(r['rotation'],r['leak'])for r in rows)>1.e-7:raise ArithmeticError(rows)
    write('audio_invariance',rows)
def simulated():
    configs=[(0.,0.,.04),(.01,.01,.04),(.04,.01,.36),(.25,.01,.36),(.04,.03,1.2),(.05,.09,.8)]
    rows=[]
    n=24576
    for idx,(D,S,v)in enumerate(configs):
        seed=2310000200+idx;rng=np.random.default_rng(seed)
        t=np.arange(H+8)
        init=rng.uniform(-np.pi,np.pi,size=(n,1));nu=rng.normal(size=(n,1))*np.sqrt(S)
        drift=rng.normal(size=(n,len(t))).cumsum(1)*np.sqrt(D)
        noise=rng.normal(size=(n,len(t)))*np.sqrt(v)
        y=char(init+nu*t+drift+noise)
        r=y[:,:H];f=char(rng.uniform(-np.pi,np.pi,size=(n,4)))
        target=f*y[:,T]
        R=np.full(r.shape,v);Rf=np.full(f.shape,v)
        full,_,check=posterior(r,f,R,Rf,D,S)
        models=dict(branch=full,nearest=posterior(r,f,R,Rf,D,S,1)[0],
            frozen=posterior(r,f,R,Rf,0.,S+D/(H-1))[0],
            linear=best_linear(r,f,R,Rf,D,S),
            mean=f*r.mean(1,keepdims=True),last=f*r[:,[-1]])
        base=(abs(full-target)**2).mean(1)
        for key,pred in models.items():
            risk=abs(pred-target)**2
            delta=risk.mean(1)-base
            distance=abs(full-pred)**2
            residual=delta-distance.mean(1)
            rows.append(dict(cfg=idx,n=n,seed=seed,D=D,S=S,v=v,key=key,risk=risk.mean(),
                       improvement=delta.mean(),se=delta.std(ddof=1)/np.sqrt(n),distance=distance.mean(),
                       identity_residual=residual.mean(),se_identity=residual.std(ddof=1)/np.sqrt(n),
                       bound=check.mean(),large=(check>.01).mean()))
        print(idx,'full',round(base.mean(),6),'mean err bound',float(check.mean()),flush=True)
    write('audio_synthetic',rows)
if __name__=='__main__':verify();invariance();simulated()
