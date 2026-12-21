"""Enumerate finite binary experiments, including score ties and saturation."""
from common import np,save
from scipy.stats import binom
from ends_geo_bound import gain,reward
from ends_geo_pf_decision import psi,correction,universal,potential,potential_knots,transform

def ranks(f,p):
    d=f[:,None]-f[None,:]
    lo=2.*((d>0)@p)-1.
    hi=2.*((d>=0)@p)-1.
    return lo,hi

def exact(f,p,a):
    """Average over the independent within-tie rank uniforms analytically."""
    lo,hi=ranks(f,p)
    s=np.tanh(f)
    pair=p[:,None]*p[None]
    width=hi-lo
    same=f[:,None]==f[None,:]
    v=(pair*same*width[:,None]).sum()*a/3.
    i,j=np.where(f[:,None]>f[None,:])
    t=(s[i]-s[j])/a
    h=lambda x:np.maximum(x-t,0.)**3
    u=h(hi[i]-lo[j])-h(lo[i]-lo[j])-h(hi[i]-hi[j])+h(lo[i]-hi[j])
    w=a*u/(6.*width[i]*width[j])
    return v+2.*np.sum(pair[i,j]*w)

def one(seed):
    g=np.random.default_rng(seed)
    n=int(g.integers(3,20))
    p=g.uniform(.2,1.,size=n);p/=p.sum()
    r=g.normal(size=n)
    r-=p@r
    r*=g.uniform(.25,1.)/abs(r).max()
    h=np.arctanh(r)
    f=h+g.normal(size=n)*g.choice([0.,.025,.25,2.,8.])
    if seed%3:
        d=g.choice([0,1,2])
        f=np.round(f,d)
    if seed%17==0:f[:]=0.
    G=p@gain(r)
    B=G-p@reward(f,r)
    def q(v):
        z=np.sign(v[:,None]-v[None])
        return .5+(p*r)@z@p,.5+.5*p@(r*np.sign(v)),.25*(1.+p@(np.tanh(v)**2-2.*np.tanh(v)*r))
    A,C,D=q(h)
    a,c,d=q(f)
    ua,uc,ud=universal(G)
    global_auc=2.*universal(B)[0]-1.
    grid=np.exp2(np.arange(-7.,5.))
    pot=potential(g.normal(size=40),grid,32)
    lo,hi=ranks(f,p)
    X=f[None]-grid[:,None]*(lo+hi)[None]*.5
    phi=transform(X,grid,pot)
    direct=np.max(psi(X[:,:,None]+grid[:,None,None]*pot[0][None,None])-pot[1][:,None],axis=2)
    assert np.max(abs(phi-direct))<1.e-10
    dual=np.min((B+(phi-psi(f)[None])@p)/grid)
    aa=1.;ac=1.
    for alpha in np.exp2(np.arange(-7.,5.)):
        corr=exact(f,p,alpha)
        assert corr>=-1.e-10
        aa=min(aa,B/alpha+corr)
        ac=min(ac,(B+p@np.maximum(0.,psi(abs(f)-alpha)-psi(f)))/alpha)
    vals=dict(seed=seed,n=n,ties=n-len(np.unique(f)),gap=B,
                aucmargin=aa-(A-a),accmargin=ac-(C-c),briermargin=.5*B-(d-D),
                aucuniv=ua-A,accuniv=uc-C,brieruniv=D-ud,
                aucglobal=global_auc-(A-a),auctransport=dual-(A-a))
    assert min(list(vals.values())[3:])>-1.e-9,vals
    return vals

def simple(seed):
    g=np.random.default_rng(seed)
    n=g.integers(3,40)
    f=np.round(g.normal(size=n),1)
    alpha=np.exp2(np.arange(-5.,4.))
    a,b=correction(f,alpha,seed+1)
    t=np.random.default_rng(seed+1).random(n)
    order=np.lexsort((t,f));s=np.tanh(f[order])
    zz=0.
    rank=np.arange(n)
    for i in range(n):
        for j in range(i):
            freq=np.mean(((rank>j)&(rank<i))[(rank!=i)&(rank!=j)])
            zz+=np.maximum(0.,2.*freq*alpha-s[i]+s[j])
    err=np.max(abs(a-2.*zz/(n*(n-1))))
    p=g.random()
    k=np.arange(n-1)
    h=g.random()*2.
    law=binom.pmf(k,n-2,p)
    mean=np.maximum(0.,2.*alpha[:,None]*k[None,:]/(n-2.)-h)@law
    diff=mean-np.maximum(0.,2.*alpha*p-h)
    assert err<1.e-10 and min(diff)>-1.e-10
    return dict(seed=seed,n=n,rankerr=err,jensen_min=min(diff),jensen_max=max(diff))

def attainable(seed):
    """Symmetric score law attaining the transport dual at its own budget."""
    g=np.random.default_rng(seed)
    size=int(g.integers(2,15))
    half=g.choice([.05,.5,1.,4.])*g.uniform(0.,1.,size)
    f=np.sort(np.r_[-half,half])
    a=float(10.**g.uniform(-2.,1.))
    n=len(f)
    u=(2.*np.arange(n)+1.)/n-1.
    x=f-a*u
    order=np.argsort(x)
    p,w=np.polynomial.legendre.leggauss(32)
    v=u[:,None]+p[None]/n
    X=x[order]
    h=X[:,None]+a*v
    r=np.tanh(h)
    avg=lambda q:np.mean(q@w)*.5
    true=avg(r*(v-u[order,None]))
    B=avg(gain(r)-reward(f[order,None],r))
    dual=(B+avg(psi(h)-psi(f[order,None])))/a
    err=max(abs(avg(r)),abs(true-dual))
    excess=[]
    for level in (1,8):
        m=n*level
        knots=np.linspace(-1.,1.,m+1)
        barrier=np.repeat(X,level)[None]
        cost=potential_knots(knots,barrier,np.array([a]))
        phi=transform(X[None],np.array([a]),cost)[0]
        bound=(B+np.mean(phi-psi(f[order])))/a
        gap=bound-true
        assert -1.e-9<=gap<=a/(3.*m*m)+1.e-9,(gap,a,m)
        excess.append(gap)
    assert err<1.e-9
    return dict(seed=seed,n=n,a=a,B=B,regret=true,error=err,coarse=excess[0],fine=excess[1])

def reversed_rank(a):
    u,w=np.polynomial.legendre.leggauss(512)
    r=-np.tanh(a*u)
    info=.5*w@gain(r)
    true=-w@(r*u)
    row=dict(a=a,information=info,regret=true,
             root_ratio=true/(2.*np.sqrt(2.*info/3.)),
             upper=2.*universal(info)[0]-1.)
    for j,eps in enumerate((1.e-2,1.e-5,1.e-8)):
        B=info-.5*w@reward(eps*a*u,r)
        high=2.*universal(B)[0]-1.
        row['budget'+str(j)]=B
        row['excess'+str(j)]=high-true
        assert high>=true-1.e-8
    assert abs(row['upper']-true)<1.e-6
    return row

def check():
    q=[one(3012510000+i)for i in range(256)]
    save('ends_geo_pf_decision_check',q)
    print({k:min(x[k]for x in q)for k in list(q[0])[3:]})
    z=[simple(3012511000+2*i)for i in range(128)]
    save('ends_geo_pf_decision_rank_check',z)
    print(max(x['rankerr']for x in z),min(x['jensen_min']for x in z),max(x['jensen_max']for x in z))
    u=[attainable(3012512000+i)for i in range(128)]
    save('ends_geo_pf_decision_attain',u)
    print(max(x['error']for x in u),max(x['fine']for x in u))
    a=[reversed_rank(v)for v in (.001,.01,.1,.5,1.,2.,4.,8.,16.)]
    save('ends_geo_pf_decision_sharp',a)
    print(a[0],a[-1])

if __name__=='__main__':check()
