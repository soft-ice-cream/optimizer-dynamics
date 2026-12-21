"""Conditional second moments including nonzero pseudo-moments."""
from rotorx_teacher import *
from scipy.linalg import eigh
def realify(x):return np.concatenate([x.real,x.imag],-1)
def complexify(v):
    k=v.shape[-1]//2
    return v[...,:k]+1j*v[...,k:]
def diagonal(A):
    Z=np.zeros_like(A)
    return np.concatenate([np.concatenate([A,Z],-1),np.concatenate([Z,A],-1)],-2)
def moments(gaps,D,rho2,nu2):
    g,K=law(gaps,D,rho2)
    t=np.asarray(gaps,dtype=float)
    time=t[:,None]+t+2.*np.minimum(t[:,None],t)
    J=np.exp(-.5*D[:,None,None]*time)
    Q=J*rho2[:,None,None]**(1.+np.eye(len(t)))*nu2[:,None,None]
    real=.5*np.concatenate([np.concatenate([K+Q.real,Q.imag],-1),
                              np.concatenate([Q.imag,K-Q.real],-1)],-2)
    B=diagonal(g[:,:,None])
    return B,real,Q
def estimate(residual):
    V=dyn.variance(residual,1)
    D=np.clip(dyn.variance(residual,2)-V,0.,.35)
    rho2=np.exp(-.5*np.maximum(.0001,V-D))
    # Learn nu2 = E[exp(2i psi_0) | history] by its complex linear projection
    # onto the past squared relative phasors under the working law.
    g,K=law(I[::-1],4.*D,rho2**4)
    w=np.linalg.solve(K,g[...,None])[...,0]*rho2[:,None]**2
    nu2=bound(np.sum(w*residual**2,axis=1))
    return D,rho2,nu2
def label(d,light,external_rate=None):
    p=d['hist']
    if external_rate is None:
        ratio,_=slope(p[:,:,0],light[:,:H],d['frequency'],.2)
        rate=np.median([np.median(ratio[d['ids']==g])for g in np.unique(d['ids'])])
    else:rate=float(external_rate)
    ph=angles(light,np.full(len(light),rate),d['frequency'],.2)
    residual=unit(p[:,:,1])*ph[:,:H].conj()**2
    D,rho2,nu2=estimate(residual)
    src=ph[:,T]**2
    B,R,Q=moments(HORIZONS,D,rho2,nu2)
    P=projection(B,R)
    v=realify(d['target']*src.conj())
    z=complexify(np.einsum('nij,nj->ni',P,v))*src
    err=abs(P@B-B).max()
    if not np.isfinite(z).all()or err>1.e-8:raise ArithmeticError(err)
    return z,dict(rate=rate,D=np.mean(D),rho2=np.mean(rho2),nu2=np.mean(abs(nu2)),Berr=err,
                  L2=np.mean(abs(z)**2),high=abs(z).max())
def example(D,s,theta,initial,seed,n=196608):
    h=np.array(HORIZONS,dtype=float)
    phases=np.array([char(2.*theta)*np.exp(-2.*initial)])
    dx=np.array([D]);r=np.array([np.exp(-s)])
    B,R,Q=moments(h,dx,r,phases)
    g,K=law(h,dx,r)
    Pa=diagonal(projection(g[...,None],K))[0]
    Pb=projection(B,R)[0]
    mu=realify(g[0]*np.exp(-.5*(s+initial))*char(theta))
    V=R[0]-np.outer(mu,mu)
    ea,ua=eigh(Pa@V@Pa.T,V);eb=eigh(Pb@V@Pb.T,V)[0]
    worst=ua[:,-1];best=Pb.T@worst
    rng=np.random.default_rng(seed)
    W=np.zeros((8,8));val=[]
    for _ in range(n//4096):
        increments=rng.normal(size=(4096,len(h)))*np.sqrt(np.diff(np.r_[0.,h])*D)
        init=theta+rng.normal(size=(4096,1))*np.sqrt(initial)
        z=np.cumsum(increments,axis=1)+init+rng.normal(size=(4096,len(h)))*np.sqrt(s)
        rows=realify(char(z))
        W+=rows.T@rows/n
        val.append((rows-mu)@np.column_stack([worst,Pa.T@worst,best]))
    Z=np.concatenate(val)
    expected=np.array([1.,ea[-1],best@V@best])
    actual=np.mean(Z**2,axis=0)
    se=np.std(Z**2,axis=0,ddof=1)/np.sqrt(n)
    assert np.all(abs(actual-expected)<6.*se+1.e-12)
    check=np.max(abs(W-R[0]))
    assert check<.02 and eb[-1]<1.+1.e-8 and ea[-1]>1.-1.e-8
    return dict(D=D,s=s,theta=theta,initial=initial,n=n,seed=seed,err=check,max_pseudo=abs(Q).max(),
                worst_complex=ea[-1],worst_real=eb[-1],witness_real=expected[2],
                mc_hard=actual[0],mc_complex=actual[1],mc_real=actual[2],
                se_hard=se[0],se_complex=se[1],se_real=se[2],
                idempotent=max(abs(Pb@Pb-Pb).max(),abs(Pa@Pa-Pa).max()),
                **{f'w{i}':v for i,v in enumerate(worst)})
def check():
    rows=[]
    for j,(D,s,theta,initial)in enumerate(((.0,.08,.2,0.),(.01,.01,.7,0.),
        (.05,.01,.4,0.),(.03,.1,.2,.01),(.1,.25,-.5,.01),(.2,.2,0.,.1),(.03,.01,.4,30.))):
        rows.append(example(D,s,theta,initial,2300600000+j))
        print(j,rows[-1]['worst_complex'],rows[-1]['worst_real'],rows[-1]['witness_real'])
    write('projection_witness',rows)
def train_real(worker=0,total=1):
    d=data('rotor2',True);z=load(file('rotor2'))
    optical=load(LAMP)['samples'].astype(complex).repeat(4,axis=0)
    rows=[]
    for f in range(worker,24,total):
        start=time.perf_counter()
        for n in SIZES:
            a,b,c=train_ids(d,f,n)
            y,est=label(cut(d,a),optical[a])
            tr=cut(z,a);va=cut(z,b)
            for seed in local_seeds(f):
                dest=gate_weight(f,n,'realGLS',seed)
                if dest.exists():model=load(dest)
                else:
                    t=time.perf_counter()
                    model=fit(tr,y,np.ones(a.sum()),va,d['target'][b],np.ones(b.sum()),'half',seed)
                    model.update(fold=f,teacher='realGLS',n=n,seconds=time.perf_counter()-t)
                    archive(dest,model,True)
                rows.append(dict(fold=f,n=n,seed=seed,valid=float(model['valid']),epoch=int(model['epoch']),
                         reload=float(model['err']),seconds=float(model['seconds']),**est))
        print(f,len(rows),round(time.perf_counter()-start,1),flush=True)
    write(f'realgls_train_{worker}_{total}',rows)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:train_real(*map(int,sys.argv[1:]))
