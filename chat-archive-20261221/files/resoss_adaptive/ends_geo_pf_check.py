"""Independent density replay and finite-alphabet CSMC identities."""
from common import np,save
from period_core import draws
from itertools import product
from scipy.special import logsumexp
import ends_geo_pf as pf

def replay(m,K,c,seed,clock):
    tau=c/K
    d=draws(4,K,m,seed,tau,clock)
    rng=np.random.default_rng(seed+1)
    b=pf.feedback.bundle(d,m,tau,rng,cap=1.,details=True)
    y,M,raw=pf.feedback.draw(b)
    state=pf.chart.prepare(y,m,tau)
    truth=pf._truth(d,b)
    n=len(M)
    b0=pf.particles(state,rng,truth=truth,count=3,pool=4,threshold=0.,replay=True)
    s=b0['s'];x=b0['x'];X=b0['X'];C=b0['C'];ids=b0['owner']
    sign=np.ones(len(s))
    # Replay both normalized proposal densities and the actual physical
    # sensor trajectory all at once, independent of incremental weights.
    a=pf.dual._endpoint(state,ids,s,sign,rng,x=x[:,0],xi=X[:,:,0],clk=C[:,:,0],recenter=(1,1.))
    b=pf.dual._endpoint(state,ids,s,-sign,rng,x=x[:,1],xi=X[:,:,1],clk=C[:,:,1],recenter=(1,1.))
    ab=pf.dual.paired(y[ids],s,x[:,0],X[:,:,0],C[:,:,0],sign,m,tau)
    pos=-np.logaddexp(0.,-2.*ab['odd'])
    neg=-np.logaddexp(0., 2.*ab['odd'])
    wp0=pos-a['logA']+.5*ab['anchor_energy']
    wn0=neg-b['logA']+.5*ab['other_energy']
    ref=b0['Z']-np.logaddexp(wp0,wn0)
    assert np.isfinite(ref).all()
    err=np.max(abs(ref-b0['logw'].ravel()))
    odd=np.max(abs(np.tanh(ab['odd'])-b0['signs'].ravel()))
    alt=max(np.max(abs(ab['xi']-X[:,:,1])),np.max(abs(ab['clk']-C[:,:,1])))
    rows=[]
    for policy in ('target','proposal'):
        t=pf.particles(state,rng,truth=truth,count=4,pool=4,threshold=.75,policy=policy)
        anchor=np.max(abs(t['raw']-raw))
        assert max(err,odd,alt,anchor)<1.e-7
        rows.append(dict(m=m,K=K,c=c,clock=clock,policy=policy,seed=seed,
            density=err,sign=odd,alt=alt,anchor=anchor,steps=t['resampled'].mean()))
    return rows

def atoms(threshold):
    """Exhaust an adaptive two-particle, one-resampling-time model."""
    # x is the initial latent bit, z a subsequent bit. The final signed
    # mean depends on both. g1 and g2 are unnormalized target/proposal ratios.
    p=np.array([.64,.36])
    q=np.array([[.32,.68],[.81,.19]])
    g1=np.array([2.3,.45])
    g2=np.array([[2.2,.2],[.45,1.65]])
    r=np.array([[.96,-.28],[-.63,.19]])
    mass=p[:,None]*g1[:,None]*q*g2
    target=mass/mass.sum()
    rho=(target*r).sum()
    a=np.zeros(6);b=np.zeros(6)
    for x in product(range(2),repeat=2):
        x=np.array(x)
        v=g1[x]
        w=v/v.sum()
        adapt=(w@w)*2.*threshold>1.
        # Conditional first particle retained with ancestor zero.
        choices=range(2)if adapt else [1]
        for h in choices:
            prob=w[h]if adapt else 1.
            xx=x[[0,h]]
            for z in product(range(2),repeat=2):
                z=np.array(z)
                ww=g2[xx,z]*(1. if adapt else v)
                rr=ww@r[xx,z]/ww.sum()
                c=target[x[0],z[0]]*p[x[1]]*prob*q[xx[1],z[1]]
                a+=c*np.array([1.,rr,rr*rr,rr*r[xx[0],z[0]],float(adapt),rr**3])
        # Independent ordinary filter, tilted by its normalizer.
        choices=product(range(2),repeat=2)if adapt else [(0,1)]
        for h in choices:
            h=np.array(h)
            xx=x[h]
            prob=np.prod(w[h])if adapt else 1.
            for z in product(range(2),repeat=2):
                z=np.array(z)
                ww=g2[xx,z]*(1. if adapt else v)
                rr=ww@r[xx,z]/ww.sum()
                Z=(v.mean()if adapt else 1.)*ww.mean()
                c=Z/mass.sum()*np.prod(p[x])*prob*np.prod(q[xx,z])
                b+=c*np.array([1.,rr,rr*rr,rr*rr,float(adapt),rr**3])
    err=max(abs(a[0]-1.),abs(a[1]-rho),abs(a[2]-a[3]),np.max(abs(a-b)))
    assert err<1.e-12
    return dict(threshold=threshold,target=rho,actual=a[1],resample=a[4],error=err)

def check():
    rows=[]
    for i,(K,c)in enumerate(((12,.03),(12,1.),(12,8.64),(48,1.))):
        for m in (1,2,3):
            for j,clock in enumerate(('independent','shared')):
                rows.extend(replay(m,K,c,3008401000+100*i+10*m+2*j,clock))
    save('ends_geo_pf_replay',rows)
    r=[atoms(a)for a in (0.,.5,.8,1.)]
    save('ends_geo_pf_atoms',r)
    print({k:max(v[k]for v in rows)for k in ('density','sign','alt','anchor')},r)

if __name__=='__main__':check()
