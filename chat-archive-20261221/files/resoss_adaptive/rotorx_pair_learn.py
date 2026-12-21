"""Learn two-step angular attenuation from unbiased moment equations."""
from rotorx_pair import *
from scipy.stats import t as student
from scipy.special import expit
from numpy.polynomial.legendre import leggauss
NODES,MASS=leggauss(80)
MASS=MASS/2.
def basis(u):
    return np.stack([np.ones_like(u),np.sqrt(3.)*u,np.sqrt(5.)*(1.5*u**2-.5)],axis=1)
def fit(x,stats,mode='quadratic'):
    # Negative example weights are needed. Protect only the empirical matrix.
    w,v=stats.T
    size=w.mean()
    if size<=1.e-14:return np.zeros(x.shape[1])
    G=(x.T*w)@x/len(x)
    g=x.T@v/len(x)
    if mode=='quotient':
        # Strong plug-in baseline: regress numerator and denominator separately.
        K=x.T@x/len(x)+np.eye(x.shape[1])*1.e-6
        return np.linalg.solve(K,np.column_stack([g,x.T@w/len(x)]))
    a,b=np.linalg.eigh(G)
    return b@((b.T@g)/(np.maximum(a,.05*size)+.00001*size))
def predict(x,beta):
    y=x@beta
    if y.ndim==2:
        v,w=y.T
        y=np.where(w>1.e-12,v/np.maximum(w,1.e-12),0.)
    return y.clip(0.,1.)
def instrument(x,stats,reg=.02):
    W=stats[...,0];V=stats[...,1]
    b=W.mean(0)
    pilot=predict(x,fit(x,stats[:,0]))
    U=V-W*pilot[:,None]
    r=U.T@U/len(x)
    g=np.linalg.solve(r+np.eye(len(b))*max(1.e-12,reg*np.trace(r)/len(b)),b)
    return g/max(1.e-12,b@g)
def crossfit(x,s):
    if s.shape[1]==1:return s[:,0]
    y=np.empty((len(x),2))
    j=np.arange(len(x))%2
    for label in (0,1):
        test=j==label
        w=instrument(x[~test],s[~test])
        y[test]=np.einsum('nkd,k->nd',s[test],w)
    return y
def neural(u,stats,query,seed,hidden=16,epochs=96):
    """Train a small tanh regressor on the identical signed empirical loss."""
    rng=np.random.default_rng(seed)
    w,v=stats.T
    if w.mean()<=1.e-14:return np.zeros(len(query))
    w,v=w/w.mean(),v/w.mean()
    a=np.r_[rng.normal(size=hidden),rng.uniform(-1.,1.,hidden),np.zeros(hidden+2)]
    mu=np.zeros_like(a);nu=mu.copy()
    def forward(u):
        hidden0=np.tanh(u[:,None]*a[:hidden]+a[hidden:2*hidden])
        return hidden0,a[-1]+u*a[-2]+hidden0@a[2*hidden:-2]/np.sqrt(hidden)
    for k in range(1,epochs+1):
        y,p=forward(u)
        r=(w*p-v)/len(u)
        q=(1.-y**2)*r[:,None]*a[2*hidden:-2]/np.sqrt(hidden)
        g=np.r_[u@q,q.sum(0),r@y/np.sqrt(hidden),u@r,r.sum()]
        g[2*hidden:-2]+=.0005*a[2*hidden:-2]
        mu=.9*mu+.1*g;nu=.999*nu+.001*g**2
        step=.015*(1.+np.cos(np.pi*k/epochs))*.5
        a-=step*(mu/(1.-.9**k))/(np.sqrt(nu/(1.-.999**k))+1.e-8)
    return forward(query)[1].clip(0.,1.)
def generate(n,seed,law,scale,sign):
    rng=np.random.default_rng(seed)
    allx=[];est=[]
    for sl in parts(n,512):
        u,z=simulate(sl.stop-sl.start,rng,scale,sign,law)
        allx.append(u)
        est.append(combine(z))
    return np.concatenate(allx),mixed(est)
def evaluate(u,est,query=NODES,networks=(),seed=2314501000):
    x=basis(u);q=basis(query)
    outputs={'zero':np.zeros(len(query))};details={}
    for name,data0 in est.items():
        s=crossfit(x,data0)
        outputs[name]=predict(q,fit(x,s))
        details[name]=(s[:,0].mean(),s[:,1].mean(),np.mean(s[:,0]<0.))
        if name in networks:outputs['net_'+name]=neural(u,s,query,seed)
        if name in ('sphere_all','sphere_lags','sphere_power','phase','second_all','single'):
            outputs['quotient_'+name]=predict(q,fit(x,s,'quotient'))
        if name.endswith(('_all','_lags')):
            flat=data0.mean(1)
            outputs['plain_'+name]=predict(q,fit(x,flat))
    if not all(np.isfinite(v).all()for v in outputs.values()):raise ArithmeticError
    return outputs,details
def trial(n,case,law,scale,seed,sign,networks=()):
    u,s=generate(n,seed,law,scale,sign)
    p,d=evaluate(u,s,networks=networks,seed=seed)
    # No target or hidden parameter enters the empirical loss.
    t=truth(NODES,scale,sign)
    rows=[]
    for method,y in p.items():
        h=d.get(method,('','',''))
        rows.append(dict(n=n,case=case,law=law,scale=scale,seed=seed,sign=sign,key=method,
                  risk=MASS@(t-y)**2,mae=MASS@abs(t-y),bias=MASS@(y-t),slope=MASS@(NODES*y),
                  ideal_slope=MASS@(NODES*t),curvature=h[0],rhs=h[1],negative=h[2]))
    return rows
PILOT=(('white',.02),('white',.2),('colored',.05),('swap',.2),('window',.05),
       ('mismatch',.05),('bounded',.05),('colored',.001))
def pilot(n=1024,count=8,extended=False):
    results=[];summary=[]
    for j,(law,scale)in enumerate(PILOT):
        t=time.perf_counter()
        rows=[]
        for i in range(count):
            seed=(2314512000 if extended else 2314510000)+j*100+i
            nets=('sphere_all','sphere_lags','phase','second_all')
            rows.extend(trial(n,j,law,scale,seed,2*(i%2)-1,
                        (*nets,'sphere_cv')if extended else nets))
        results.extend(rows)
        methods=list(dict.fromkeys(r['key']for r in rows))
        scores={k:np.mean([r['risk']for r in rows if r['key']==k])for k in methods}
        print(j,law,scale,len(rows),'time',round(time.perf_counter()-t,1),sorted(scores.items(),key=lambda v:v[1])[:4],flush=True)
        for k,v in scores.items():summary.append(dict(n=n,case=j,law=law,scale=scale,key=k,risk=v,count=count))
    prefix='pair_pilot_extended'if extended else 'pair_pilot'
    if not extended:
        summary=[r for r in summary if not r['key'].endswith('_cv')]
        results=[r for r in results if not r['key'].endswith('_cv')]
    write(prefix,summary)
    write(prefix+'_each',results)
if __name__=='__main__':pilot(extended='extended'in sys.argv)
