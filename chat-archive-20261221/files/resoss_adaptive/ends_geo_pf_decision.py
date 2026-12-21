"""Turn a log-score upper bound into limits on three classification metrics.

The independent batches from the certificate study are replayed to recover
the distribution of observation-only scores. Existing posterior draws and
estimated log-score gaps are neither regenerated nor treated as new data.
"""
from common import np,time,table,save,sys
from scipy.stats import t as student,rankdata
from scipy.special import roots_legendre
from scipy.optimize import brentq
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from ends_geo_dev import DESIGN
from ends_geo_pf_certificate import quality,estimate,quad,lap
from ends_geo_bound import gain,reward

GRID=np.exp2(np.arange(-6.,7.))
MAXG=np.log(2.)
def psi(v):return np.logaddexp(v,-v)-MAXG

def reference(i,y):
    m,K,c=DESIGN[i];tau=c/K
    if c==8.64:
        a=np.clip(quad.predict(y,m,tau,clock=4,detune=9,thermal=3,sensor=3,prior_order=7),-10.,10.)
        b=np.clip(lap.predict(y,m,tau,sensor=2),-10.,10.)
        return np.clip(np.arctanh(.55*np.tanh(a)+.45*np.tanh(b)),-10.,10.)
    return np.clip(estimate('local',y,m,tau),-10.,10.)

def correction(f,step,seed):
    """AUC and accuracy corrections with conservative finite-batch rank estimates."""
    n=len(f)
    if n<3 or np.min(step)<=0.:raise ValueError('Need three records and positive steps.')
    tie=np.random.default_rng(seed).random(n)
    order=np.lexsort((tie,f))
    s=np.tanh(f[order])
    i,j=np.triu_indices(n,k=1)
    # Conditional on the two endpoints, (rank gap - 1)/(n - 2)
    # unbiasedly estimates the probability between their randomized ranks.
    distance=2.*(j-i-1.)/(n-2.)
    delta=s[j]-s[i]
    auc=np.maximum(0.,step[:,None]*distance[None]-delta[None]).mean(1)
    h=abs(f)
    acc=(np.maximum(0.,psi(h[None]-step[:,None])-psi(h)[None]).mean(1)/step)
    return auc,acc

def mid(f):
    n=len(f)
    return (2.*rankdata(f,method='average')-n-1.)/(n-1.)

def potential(f,step,knots=128):
    """Dual uniform-rank potential from a separate pilot score distribution."""
    step=np.atleast_1d(step)
    v=np.linspace(-1.,1.,knots+1)
    t=(v[1:]+v[:-1]+2.)/4.
    x=f[None]-step[:,None]*mid(f)[None]
    barrier=np.quantile(x,t,axis=1).T
    return potential_knots(v,barrier,step)

def potential_knots(v,barrier,step):
    knots=len(v)-1
    assert barrier.shape==(len(step),knots) and np.min(np.diff(barrier,axis=1))>=0.
    assert np.max(abs(np.diff(v)-2./knots))<1.e-12
    diff=psi(barrier+step[:,None]*v[None,1:])-psi(barrier+step[:,None]*v[None,:-1])
    price=np.column_stack([np.zeros(len(step)),np.cumsum(diff,axis=1)])
    price-=np.trapezoid(price,dx=1./knots,axis=1)[:,None]
    return v,price,barrier

def transform(x,step,settings):
    """Exact c-transform for the continuous piecewise affine price on [-1,1]."""
    v,price,b=settings
    out=np.empty_like(x,dtype=float)
    for j,a in enumerate(step):
        k=np.searchsorted(b[j],x[j],side='left')
        out[j]=psi(x[j]+a*v[k])-price[j,k]
    return out

def transport(f,step,settings):
    x=f[None]-step[:,None]*mid(f)[None]
    phi=transform(x,step,settings)
    return (phi-psi(f)[None]).mean(1)/step

def pilot(i,n=512):
    m,K,c=DESIGN[i];tau=c/K
    seed=3012520000+i*100
    s=np.where(np.random.default_rng(seed+1).random(n)<.5,1.,-1.)
    y=simulate(draws(n,K,m,seed),m,AMP*s,tau)[0]
    return reference(i,y)

def one(i,old,settings,replays=None):
    m,K,c=DESIGN[i];tau=c/K
    seed=int(old['seed']);u=int(old['u']);n=int(old['n'])
    assert seed==3046000000+i*100000+u*100 and n==128
    data=draws(n,K,m,seed)
    true=np.where(np.random.default_rng(seed+1).random(n)<.5,1.,-1.)
    y=simulate(data,m,AMP*true,tau)[0]
    f=reference(i,y)
    rule='fine'if c==8.64 else'base'
    check=abs(reward(f,true).mean()-float(old['hard_'+rule]))
    for k,x in quality(f,true).items():
        check=max(check,abs(x.mean()-float(old['hard_'+k+'_'+rule])))
    assert check<1.e-9,(i,u,check)
    step=GRID*(AMP*c/np.sqrt(K))
    a,b=correction(f,step,seed+2)
    d=transport(f,step,settings)
    gap=float(old['main_gap'])
    if replays is not None:
        import ends_geo_pf_smooth as bridge
        count,pool,chunk=(9,12,16)if c==8.64 else(1,1,64)
        t=bridge.bank(data,m,tau,seed+1,count=count,pool=pool,sweeps=2,local=True,chunk=chunk)
        assert np.max(abs(t['y']-y))<1.e-11 and np.array_equal(t['anchor_sign'],true)
        assert np.all(t['M']==1.) and np.max(abs(t['label']))<=1.+1.e-10
        replays.append((f,true,gap,np.clip(t['label'],-1.,1.)))
    out=dict(i=i,m=m,K=K,c=c,u=u,n=n,seed=seed,check=check,gap=gap,
             upper=float(old['main_upper']),auc=float(old['auc_'+rule]),
             accuracy=float(old['accuracy_'+rule]),brier=float(old['brier_'+rule]),
             brier_regret=.5*gap)
    for j in range(len(step)):
        out[f'auc_regret_{j}']=gap/step[j]+a[j]
        out[f'transport_regret_{j}']=gap/step[j]+d[j]
        out[f'accuracy_regret_{j}']=gap/step[j]+b[j]
    if not np.isfinite(list(out.values())).all():raise ArithmeticError('Invalid reconstructed score.')
    return out

def run(*indices,action=False):
    if action:import ends_geo_pf_action as selective
    for i in indices or range(len(DESIGN)):
        tic=time.perf_counter()
        old=table(f'ends_geo_pf_certificate_{i}')
        assert len(old)==32
        rows=[]
        m,K,c=DESIGN[i]
        first=pilot(i)
        settings=potential(first,GRID*(AMP*c/np.sqrt(K)))
        replay=[]if action else None
        for row in old:
            rows.append(one(i,row,settings,replay))
            if len(rows)%4==0:save(f'ends_geo_pf_decision_{i}',rows)
        if action:selective.generate(i,first,replay)
        print('decision',i,round(time.perf_counter()-tic,1),
              max(q['check']for q in rows),flush=True)
    if not indices:
        report()
        if action:selective.report()

def actions(*indices):
    run(*indices,action=True)

def universal(upper):
    """Sharp population limits for a binary experiment with balanced priors."""
    u=np.clip(upper,0.,MAXG)
    if u==MAXG:return 1.,1.,0.
    if u==0.:return .5,.5,.25
    q=min(1.,brentq(lambda r:float(gain(np.asarray([r]))[0])-u,0.,1.,xtol=1.e-14)+1.e-12)
    # Quadrature chooses a dual parameter only. The bound uses a convex
    # composite trapezoidal upper sum on [0,1].
    pts,wt=roots_legendre(128)
    def info(t):return np.dot(wt,gain(np.tanh(t*pts)))*.5
    left=0.;right=2.
    while info(right)<u and right<128.:right*=2.
    if info(right)<u:auc=1.
    else:
        v=brentq(lambda t:info(t)-u,left,right)
        trap=np.trapezoid(psi(np.linspace(0.,v,4097)),dx=1./4096.)
        auc=min(1.,.5+(u+trap+1.e-14)/v)
    return auc,.5*(1.+q),.25*(1.-q*q)

def report():
    per=[];summary=[]
    tests=len(DESIGN)*(1+3*len(GRID))
    crit=student.ppf(1.-.05/tests,31)
    info_crit=student.ppf(1.-.05/(2*len(DESIGN)),31)
    for i,(m,K,c)in enumerate(DESIGN):
        q=table(f'ends_geo_pf_decision_{i}')
        assert len(q)==32
        for u,row in enumerate(q):
            assert (int(row['i']),int(row['u']),int(row['m']),int(row['K']),float(row['c']))==(i,u,m,K,c)
            assert int(row['seed'])==3046000000+i*100000+u*100 and float(row['check'])<1.e-9
        def values(key):return np.array([float(x[key])for x in q])
        def avg(key):return values(key).mean()
        def se(key):return values(key).std(ddof=1)/np.sqrt(len(q))
        info=avg('upper')+info_crit*se('upper')
        upper=universal(info)
        bound=avg('gap')+info_crit*se('gap')
        global_auc=2.*universal(bound)[0]-1.
        out=dict(i=i,m=m,K=K,c=c,rule='fine'if c==8.64 else'base',
                 check=np.max(values('check')),gap=avg('gap'),info_upper=info,comparisons=tests,
                 gap_upper=bound,global_auc_regret=global_auc,
                 global_auc_sqrt=2.*np.sqrt(2.*bound/3.))
        for key,bound in zip(('auc','accuracy','brier','transport'),(*upper,upper[0])):
            if key!='transport':
                out[key]=avg(key)
                out[key+'_universal']=bound
            rows=[]
            for j,alpha in enumerate((1.,)if key=='brier'else GRID*(AMP*c/np.sqrt(K))):
                s=key+'_regret'+(''if key=='brier'else f'_{j}')
                item=dict(i=i,m=m,K=K,c=c,metric=key,j=j,step=alpha,mean=avg(s),se=se(s),
                        upper=avg(s)+crit*se(s),critical=crit)
                rows.append(item);per.append(item)
            best=min(rows,key=lambda t:t['upper'])
            assert best['upper']>=0.
            for name in ('step','mean','se','upper'):out[key+'_regret_'+name]=best[name]
        out['best_auc_upper']=min(out['auc_regret_upper'],out['transport_regret_upper'])
        summary.append(out)
        print(i,*['%.4g'%out[k+'_regret_upper']for k in ('auc','transport','accuracy','brier')])
    assert len(per)==tests
    save('ends_geo_pf_decision_grid',per)
    save('ends_geo_pf_decision_summary',summary)

if __name__=='__main__':{'run':run,'report':report,'actions':actions}[sys.argv[1]](*map(int,sys.argv[2:]))
