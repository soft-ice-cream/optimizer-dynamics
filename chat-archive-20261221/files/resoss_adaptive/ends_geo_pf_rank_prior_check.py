"""Cross-check the arbitrary-prior AUC theorem and its main intermediate claims."""
from common import np,save
from itertools import combinations
from scipy.special import roots_legendre
from scipy.optimize import isotonic_regression
from ends_geo_bound import gain,reward
import ends_geo_pf_rank_prior as rank

P=(.001,.01,.05,.20,.35,.50,.75,.90,.99,.999)
SLOPE=(.01,.1,.5,1.,2.,8.,24.,128.)
NODES,WEIGHTS=roots_legendre(96)

def independent(a,mu):
    """Panel quadrature with a separately solved intercept."""
    from scipy.optimize import brentq
    n=max(1,int(np.ceil(a/3.)))
    v=((2.*np.arange(n)[:,None]+1.+NODES[None])/n-1.).ravel()
    w=np.tile(WEIGHTS*.5/n,n)
    root=brentq(lambda c:w@np.tanh(c+a*v)-mu,-a-20.,a+20.,xtol=1.e-14)
    r=np.tanh(root+a*v)
    M=w@(v*r)
    I=w@gain(r)-gain(mu)
    C=w@(np.logaddexp(root+a*v,-root-a*v)-np.log(2.))-root*mu+gain(mu)
    return root,C,I,M

def equality(p,a):
    mu=2.*p-1.;d=1.-mu*mu
    expected=independent(a,mu)
    coef=rank.values(a,mu)
    err=abs(np.array(coef)-expected)
    _,C,B,M=expected
    high=rank.H(B,mu,n=16384)
    total=2.*M/d
    row=dict(p=p,a=a,centre=err[0],dual=err[1],information=err[2],dispersion=err[3],
             budget=B,bound=high,regret=total,trapezoid=high-M,
             ratio=total/(2.*np.sqrt(2.*B/(3.*d))))
    assert err.max()<5.e-10 and -1.e-11<=high-M<2.e-8 and row['ratio']<=1.+1.e-9,row
    for j,eta in enumerate((.01,.0001,.000001)):
        h=a*(1.-eta)
        _,_,I0,M0=rank.values(h,mu)
        eps=eta*eta*h/(1.+h*h)
        c0=np.arctanh(mu)
        # For strictly reversed score c0 - eps V, subtract and add the
        # constant-score risk to retain accuracy for imbalanced classes.
        def actual(t):
            v=c0-t*rank.X
            return I0+t*M0+rank.W@(np.logaddexp(v,-v)-np.logaddexp(c0,-c0))
        while actual(eps)>B and eps>1.e-18:eps*=.5
        constrained=actual(eps)
        gap=2.*(M-M0)/d
        assert constrained<B+1.e-13 and gap>=-1.e-10
        row['eps'+str(j)]=eps
        row['delta'+str(j)]=B-constrained
        row['excess'+str(j)]=gap
    return row

def dispersion(x,w):
    return .5*w@abs(x[:,None]-x[None])@w

def pava(f,r,w):
    v,k=np.unique(f,return_inverse=True)
    weights=np.bincount(k,weights=w)
    means=np.bincount(k,weights=w*r)/weights
    return np.clip(isotonic_regression(means,weights=weights).x[k],-1.,1.)

def trial(seed,p):
    """Generate class conditionals first so the direct AUC is independent of the rank identity."""
    g=np.random.default_rng(seed)
    mu=2.*p-1.;d=1.-mu*mu
    n=g.integers(3,25)
    x=g.dirichlet(np.repeat(g.choice([.15,.5,1.,3.]),n))
    y=g.dirichlet(np.repeat(g.choice([.25,1.,3.]),n))
    if seed%3==0:x[0]=0.;x/=x.sum()
    if seed%5==0:y[1]=0.;y/=y.sum()
    w=p*x+(1.-p)*y
    r=np.clip((p*x-(1.-p)*y)/w,-1.,1.)
    noise=g.choice([0.,.01,.2,1.,3.])
    kind=seed%7
    f=[np.arctanh(np.clip(r,-.999999999,.999999999)),
       -r*.01+np.arctanh(mu),np.zeros(n),np.log(x+1.e-16)-np.log(y+1.e-16),
       g.normal(size=n),g.integers(-2,3,size=n).astype(float),r][kind]
    f=f+noise*g.normal(size=n)
    if seed%4==0:f=np.round(f,0)
    auc=lambda q:.5+.5*x@np.sign(q[:,None]-q[None])@y
    oracle=auc(r);value=auc(f)
    J=(w*r)@np.sign(f[:,None]-f[None])@w
    G=w@gain(r);I=max(0.,G-gain(mu));B=max(0.,G-w@reward(f,r))
    z=pava(f,r,w)
    M=dispersion(r,w);m=dispersion(z,w)
    pooled=G-w@gain(z)
    shift=np.min([rank.support(a,mu)-a*(M-m)+pooled for a in SLOPE])
    cond=max(abs(w@(v*(r-z)))for v in [z==k for k in np.unique(z)])
    gap=rank.bounds(p,B)['regret']-(oracle-value)
    ceil=rank.bounds(p,I)['ceiling']-oracle
    err=max(abs(oracle-.5-M/d),abs(value-.5-J/d))
    row=dict(seed=seed,n=n,p=p,auc=oracle,score=value,B=B,I=I,
              identity=err,project=cond,pava=B-pooled,rank=M+J-2.*m,
              block=shift,margin=gap,ceiling=ceil)
    assert max(err,cond)<1.e-10 and min(B-pooled,M+J-2.*m,shift,gap,ceil)>-1.e-9,row
    return row

def enumerate_vertices(seed,n):
    """All full-rank intersections of active constraints vs all contiguous partitions."""
    g=np.random.default_rng(seed)
    x=np.sort(g.uniform(-1.,1.,size=n))
    if seed%2:x=np.round(x,1)
    if seed%5:x[1]=x[0]
    prefix=np.tril(np.ones((n,n)))[:-1]
    A=np.concatenate([np.diff(np.eye(n),axis=0),prefix],axis=0)
    b=np.r_[np.zeros(n-1),prefix@x]
    vertices=[]
    for active in combinations(range(len(A)),n-1):
        k=np.array(active)
        q=np.vstack([A[k],np.ones(n)])
        if abs(np.linalg.det(q))<1.e-7:continue
        z=np.linalg.solve(q,np.r_[b[k],x.sum()])
        if min(A@z-b)>-1.e-8:vertices.append(z)
    candidates=[]
    for block in range(2**(n-1)):
        cuts=np.array([0]+[j+1 for j in range(n-1)if (block>>j)&1]+[n])
        y=np.empty(n)
        for a,b in zip(cuts[:-1],cuts[1:]):y[a:b]=x[a:b].mean()
        candidates.append(y)
    d=abs(np.array(candidates)[:,None,:]-np.array(vertices)[None]).max(2)
    err=max(d.min(1).max(),d.min(0).max())
    step=g.uniform(.25,5.)
    z=(2.*np.arange(n)+1.)/n-1.
    mu=x.mean()
    C=rank.support(step,mu)
    objectives=[step*(z@(x-y))/n-np.mean(gain(x)-gain(y))for y in candidates]
    margin=C-max(objectives)
    assert err<1.e-9 and margin>-1.e-9
    return dict(seed=seed,n=n,tests=len(vertices),partitions=len(candidates),error=err,margin=margin)

def check():
    for p in P:
        mu=2.*p-1.
        for B in (0.,1.e-305,1.e-24,1.e-12):
            test=rank.bounds(p,B)['regret']
            reference=np.sqrt(B)*np.sqrt(2./(3.*p*(1.-p)))
            assert abs(test-reference)<=reference*1.e-12
    v=[enumerate_vertices(3012600000+j*10+n,n)for j in range(5)for n in range(2,8)]
    save('ends_geo_pf_rank_vertices',v)
    print('vertices',max(q['error']for q in v),min(q['margin']for q in v))
    z=[trial(3012601000+i,P[i%len(P)])for i in range(640)]
    save('ends_geo_pf_rank_finite',z)
    print('finite',*[max(q[k]for q in z)for k in ('identity','project')],
          *[min(q[k]for q in z)for k in ('pava','rank','block','margin','ceiling')])
    r=[equality(p,a)for p in P for a in SLOPE]
    save('ends_geo_pf_rank_optimal',r)
    print('sharp',*[max(q[k]for q in r)for k in
              ('centre','dual','information','dispersion','trapezoid','excess2')])
    print('ratios',min(q['ratio']for q in r if q['a']==.01),
          max(q['ratio']for q in r if q['a']==.01))

if __name__=='__main__':check()
