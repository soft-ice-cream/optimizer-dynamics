"""Two fixed-energy releases. Matched Bayes benchmark + two observation-only empirical fits."""
from common import *
import five_oracle as fo
import five_risk as fr
from scipy.special import i0e,i1e,logsumexp,gammaln
from scipy.special import roots_legendre
from scipy.stats import ncx2
R=np.array([1.13,1.77])
PROB=np.array([.55,.45])
K,M,P=fr.K,fr.M,fo.P
def posterior(r,d,rank=192,order=36,radii=R,prob=PROB,density=False):
    """Conditional radius, precision and response along F*unit. Density w.r.t. dr dlogD."""
    masses=[];outputs=[]
    for radius,w in zip(radii,prob,strict=True):
        weights,t,offset=fo._sigma_rule(d+M*(r-radius)**2,rank+2,order)
        z=M*t*(radius*r)[:,None]
        mass=i0e(z)*weights
        a=radius*i1e(z)*weights
        s=mass.sum(1)
        masses.append(np.log(s*w)+offset)
        outputs.append(np.column_stack([a.sum(1)/s,(mass*t).sum(1)/s,
                        ((mass*r[:,None]-a)*t).sum(1)/s]))
    logm=np.stack(masses)
    logp=logsumexp(logm,axis=0)
    mu=(np.exp(logm-logp)[...,None]*np.stack(outputs)).sum(0)
    if density:
        h=(rank-2)/2
        scale=h*np.log(d/(2*P))-gammaln(h)+np.log(r*M/(P*(fo.HI-fo.LO)))
        return (*mu.T,np.exp(logp+scale))
    return tuple(mu.T)
def exact(r,d,rank=192,order=36):
    def get(x,z):return np.array(posterior(x,z,rank,order))
    a,b,c=np.concatenate([get(r[i:i+1024],d[i:i+1024]) for i in range(0,len(r),1024)],axis=1)
    return a,np.zeros_like(r),b,c
def seen(y,rank):
    if rank==fo.N:return fr.extract(y)
    r,d,u,w=fr.extract(y)
    z=np.asarray(y).reshape(len(y),-1)@fo._linear_basis()[:,:rank]
    return r,np.maximum((z*z).sum(1)-M*r*r,1.e-20),u,w
def factors(y,rank=192,order=36):
    a=seen(y,rank)
    return fr.signed_factor(a,exact(*a[:2],rank,order))
def fit(y,mode='grid',steps=40):
    """Estimate the unknown amplitude law using the residual estimate of measurement variance."""
    r,d=fr.extract(y)[:2]
    rho=d/K
    iv=M/rho
    if mode=='pair':
        # The number of release energies is supplied, values and probabilities are not.
        radius=np.quantile(r,[.25,.75]);mass=np.array([.5,.5])
        for _ in range(steps):
            x=r[:,None]*radius*iv[:,None]
            a=i0e(x)
            pr=np.exp(-.5*(r[:,None]-radius)**2*iv[:,None])*a*mass
            pr/=np.maximum(1.e-300,pr.sum(1,keepdims=True))
            mass=pr.mean(0)
            w=iv[:,None]*pr
            radius=(w*r[:,None]*i1e(x)/a).sum(0)/w.sum(0)
        return dict(task=mode,radius=radius,mass=mass)
    if mode!='grid':raise ValueError(mode)
    # Uniform mesh estimated from the same training pool, separate per model.
    radius=np.linspace(max(.1,r.min()-.1),r.max()+.1,144)
    log=-.5*(r[:,None]-radius)**2*iv[:,None]
    a=i0e(r[:,None]*radius*iv[:,None])*np.exp(log-log.max(1,keepdims=True))
    mass=np.ones(len(radius))/len(radius)
    for _ in range(steps):
        mass=mass*(a.T@(1/(a@mass)))/len(a)
    return dict(task=mode,radius=radius,mass=mass)
def coefficients(r,d,model):
    iv=M*K/d
    q=model['radius'];p=model['mass']
    # First two large-argument terms in I1/I0, common exponent and sqrt(r) terms cancel.
    def calc(r,x):
        log=-.5*(r[:,None]-q)**2*x[:,None]
        a=1./(r[:,None]*q*x[:,None])
        w=p[None]/np.sqrt(q)*np.exp(log-log.max(1,keepdims=True))
        num=w*q*(1.-.375*a-15./128*a*a)
        den=w*(1.+.125*a+9./128*a*a)
        ans=num.sum(1)/den.sum(1)
        if (r<.5).any():
            for i in np.flatnonzero(r<.5):
                z=x[i]*r[i]*q
                A=p*np.exp(log[i]-log[i].max())
                ans[i]=(A@(q*i1e(z)))/(A@i0e(z))
        return ans
    a=np.concatenate([calc(np.maximum(r[j:j+1024],1.e-12),iv[j:j+1024])for j in range(0,len(r),1024)])
    return a,np.zeros_like(r),(K-2)/d,(r-a)*(K-2)/d
def grid(n,rank=192):
    # Reuse the residual panels in five_oracle, refine amplitude panels at each release energy.
    rz,rd,w=fo._moment_rule(rank,n)
    size=len(np.unique(rd))
    _,weights=fo._legendre(n)
    dz=(rz[(n-1)*size]-rz[0])/(fo._legendre(n)[0][-1]-fo._legendre(n)[0][0])
    wd=w[:size]/(weights[0]*dz)
    knots=np.r_[0.,.012,.033,.08,.18,.32,.52,12*np.sqrt(P/M)*fo.HI]
    rr,wr=fo._panel_rule(np.concatenate([x+np.r_[-knots,knots] for x in R]),n)
    r=np.repeat(rr,size)
    d=np.tile(rd[:size],len(rr))
    v=(wr[:,None]*wd).ravel()
    a,b,c,density=np.concatenate([np.array(posterior(r[j:j+1024],d[j:j+1024],rank,48,density=True))
                                  for j in range(0,len(r),1024)],axis=1)
    return r,d,v*density,(a,np.zeros_like(r),b,c)
def information(n,rank):
    r,d,w,(a,_,b,c)=grid(n,rank)
    mom=dict(a=.5*w@(a*a),b=w@(d*b*b/(rank-2)),c=.5*w@(c*c),d=.5*w@(a*c))
    info=fo._information(mom,'full')
    return dict(n=n,rank=rank,**info,mass=w.sum(),mean_prec=w@b,moment=w@(a*r)*.5)
def check():
    # Independent ordinary sigma quadrature for 24 random records, using Bessel and ncx2.
    rng=np.random.default_rng(1291000000)
    a=rng.choice(R,65536,p=PROB)
    d=P*rng.uniform(.018,.16,len(a))**2
    r=np.hypot(a+np.sqrt(d/M)*rng.standard_normal(len(a)),np.sqrt(d/M)*rng.standard_normal(len(a)))
    D=d*rng.chisquare(K,len(a))
    z,t,c=posterior(r[:24],D[:24])
    u,w=roots_legendre(384)
    iv=1/(P*(fo.LO+(.5*u+.5)*(fo.HI-fo.LO))**2)
    alt=[]
    for x,v in zip(r[:24],D[:24]):
        s=M*iv
        z0=np.log(w)+.5*K*np.log(iv)-v*iv/2.
        p0=np.exp(z0-z0.max())
        rr=R[:,None]
        p=p0*PROB[:,None]*s*ncx2.pdf(x*x*s,2,rr*rr*s)
        arg=rr*x*s
        u=rr*i1e(arg)/i0e(arg)
        alt.append([(p*u).sum()/p.sum(),(p*iv).sum()/p.sum(),(p*iv*(x-u)).sum()/p.sum()])
    diff=np.max(abs(np.column_stack([z,t,c])-np.array(alt)),axis=0)
    assert diff.max()<1.e-7
    rows=[]
    for rank in (192,5,7,9):
        for n in (10,16):
            z=information(n,rank)
            print(z,flush=True)
            rows.append(z)
        assert abs(rows[-1]['mass']-1)<1.e-6
        assert abs(rows[-1]['mean_prec']-1/(P*fo.LO*fo.HI))<1.e-5
        assert abs(rows[-1]['moment']-.5*PROB@(R**2))<1.e-6
        assert abs(rows[-1]['total']-rows[-2]['total'])<.5
    a,j,b,c=exact(r,D)
    s2=.5*np.dot(PROB,R**2)
    def stat(x,mu):
        return dict(avg=float(x.mean()),target=float(mu),se=float(x.std(ddof=1)/np.sqrt(len(x))))
    checks=dict(precision=stat(b,1/(P*fo.LO*fo.HI)),amplitude=stat(.5*a*r,s2))
    assert all(abs(x['avg']-x['target'])<5*x['se'] for x in checks.values())
    save('five_rings_exact',rows)
    record('five_rings_check',dict(diff=diff,mc=checks))
if __name__=='__main__':check()
