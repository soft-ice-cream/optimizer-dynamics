"""Independent finite mixtures for the precision interpolation identities."""
from common import np,save
import ends_geo_slots_moment as mat
from mixture_limit import spectrum
from scipy.special import softmax,logsumexp

def covariances(g,n,d):
    U=g.normal(size=(n,d,d))
    V=g.normal(size=(n,d,d))
    S=.25*np.eye(d)+.2*(U@np.swapaxes(U,1,2))/d
    D=.1*np.eye(d)+(V@np.swapaxes(V,1,2))/d
    return S,D

def check_one(seed,d,r):
    g=np.random.default_rng(seed)
    S,D=covariances(g,13,d)
    p=g.exponential(size=len(S));p*=g.uniform(.2,1.)/p.sum()
    anchors=np.sort(g.uniform(.02,1.25,size=2*r))
    grid=np.r_[np.linspace(0.,1.7,19),anchors]
    a,b=anchors[:2]
    exact=mat.factor(S,D,p)
    comp=mat.compress(S,D,p,anchors)
    block=mat.compress(S,D,p,(a,b))
    P,Q=[np.einsum('i,iab->ab',p,v)for v in mat.raw_moments(S,D,a,b)]
    St,Dt=mat.effective(P,Q,a,b)
    fail=atom=worst=signed=residual=direct=err1=0.
    for w in grid:
        true=mat.direct(S,D,p,w)
        ref=mat.evaluate(exact,w)
        est=mat.evaluate(comp,w)
        diff=true-est
        atom=max(atom,np.max(abs(true-ref)))
        worst=max(worst,np.max(abs(diff)))
        err1=max(err1,np.max(abs(np.linalg.inv(St+w*Dt)-mat.r1_eval(P,Q,a,b,w))),
                 np.max(abs(mat.r1_eval(P,Q,a,b,w)-mat.evaluate(block,w))))
        if w in anchors:fail=max(fail,np.max(abs(diff)))
        else:signed=max(signed,-np.min(np.linalg.eigvalsh(np.sign(np.prod(w-anchors))*diff)))
        direct=max(direct,-np.min(np.linalg.eigvalsh(est)))
        if d==1:
            gap=(ref-mat.r1_eval(P,Q,a,b,w))[0,0]
            residual=max(residual,abs(gap-mat.scalar_residual(S,D,p,a,b,w)))
    assert len(comp[0])<=r*d
    assert max(fail,atom,signed,residual,direct,err1)<1.e-8
    return dict(seed=seed,d=d,r=r,nodes=len(comp[0]),anchor=fail,spectral=atom,
                exterior=signed,negative=direct,scalar=residual,effective=err1,maxgap=worst)

def binary(seed,m):
    """Verify the exact tanc representation against independent Bayes sums."""
    g=np.random.default_rng(seed)
    K=12;n=24
    weights,trend=spectrum(K)
    w=8.64*(weights-1./(6.*K*K))
    S=np.zeros((n,4,4));D=np.zeros_like(S)
    D[:,0,0]=D[:,1,1]=g.uniform(.012,.15,n)
    D[:,2,2]=D[:,3,3]=g.uniform(.012,.15,n)
    S[:,0,0]=S[:,1,1]=g.uniform(.018,.16,n)**2
    S[:,2,2]=S[:,3,3]=g.uniform(.018,.16,n)**2
    v=g.uniform(.5,1.75,n)**2
    p=g.uniform(.68,1.35);q=m*g.uniform(.68,1.35)
    D[:,1,1]+=v*p*p;D[:,3,3]+=v*q*q
    D[:,1,3]=D[:,3,1]=v*p*q*(g.random(n)<.5)
    C=S[:,None]+w[None,:,None,None]*D[:,None]
    prior=softmax(g.normal(size=n))
    i=g.choice(n,p=prior)
    h=g.uniform(-1.,1.,4)*trend[:,None]
    z=(np.linalg.cholesky(C[i])@g.normal(size=(K-1,4,1)))[:,:,0]+g.choice([-1.,1.])*h
    t=np.array([1.,-1.])
    eps=z[None]-t[:,None,None]*h
    W=np.linalg.inv(C)
    vals=-.5*np.einsum('aki,nkij,akj->na',eps,W,eps)
    vals+=np.log(prior)[:,None]-.5*np.linalg.slogdet(C)[1].sum(1)[:,None]
    logit=.5*np.diff(logsumexp(vals,axis=0)[::-1])[0]
    prob=softmax(logsumexp(vals,axis=1))
    L=np.einsum('ki,nkij,kj->n',h,W,z)
    mu=prob*mat.tanhc(L)
    G=np.einsum('n,nkij->kij',mu,W)
    direct=np.einsum('ki,kij,kj',h,G,z)
    err=max(abs(direct-np.tanh(logit)),abs(prob@np.tanh(L)-direct))
    out=dict(seed=seed,m=m,amplitude=abs(direct),error=err)
    assert err<1.e-9
    for r in (1,2,3):
        c=mat.compress(S,D,mu,w[:4*r:2])
        approx=sum(h[j]@mat.evaluate(c,w[j])@z[j]for j in range(K-1))
        out['error'+str(r)]=abs(approx-direct)
    assert out['error3']<1.e-7
    return out

def counterexample():
    """A posterior mixture can generate a non-diagonal effective sensor."""
    S=np.repeat(np.diag([.009,.004])[None],2,axis=0)
    D=np.array([[[.55,0.],[0.,1.3]],[[.55,.75],[.75,1.3]]])
    a=.10;b=.01
    P,Q=[v.mean(0)for v in mat.raw_moments(S,D,a,b)]
    s,d=mat.effective(P,Q,a,b)
    check=max(np.max(abs(np.linalg.inv(s+w*d)-mat.direct(S,D,np.array([.5,.5]),w)))for w in (a,b))
    assert check<1.e-10 and abs(s[0,1])>1.e-5
    return dict(a=a,b=b,s11=s[0,0],s12=s[0,1],s22=s[1,1],
                d11=d[0,0],d12=d[0,1],d22=d[1,1],error=check)

def run():
    rows=[check_one(3009110000+1000*d+100*r+i,d,r)for d in (1,2,4)for r in (1,2,3)for i in range(16)]
    binary_rows=[binary(3009116000+100*m+i,m)for m in (1,2,3)for i in range(64)]
    save('ends_geo_slots_moment_check',rows)
    save('ends_geo_slots_moment_binary',binary_rows)
    save('ends_geo_slots_moment_counter',[counterexample()])
    print(len(rows),{k:max(z[k]for z in rows)for k in list(rows[0])[4:]})
    print(len(binary_rows),{k:max(z[k]for z in binary_rows)for k in list(binary_rows[0])[3:]})
    print(counterexample())

if __name__=='__main__':run()
