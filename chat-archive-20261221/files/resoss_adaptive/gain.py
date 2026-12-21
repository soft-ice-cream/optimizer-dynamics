"""Invariant calibration and sign integration for an unobserved, opposed log-action drift."""
from orientation import *
from scipy.special import expit
DIR=np.array([1.,-1.])
RAMP=CLOCK/11.
FREQ=3.5
MAXGAIN=.65
def distort(x,g,shape=RAMP):
    """g has one entry per history. All rotation copies get the same drift."""
    a=np.broadcast_to(g,(len(x),)).reshape((len(x),)+(1,)*(x.ndim-1))
    return x*np.exp(.5*a*shape[:,None]*DIR)
def logr(x):return 2*np.log(np.maximum(abs(x),1.e-150))
def contrast(x):
    return 5.5*(logr(x)@DIR)@SLOPE
def estimate(x,n,normal,w=FREQ):
    y=contrast(x).reshape(-1,n)
    z=np.cos(w*y).mean(1)
    assert normal>.05
    a=np.arccos(np.clip(z/normal,np.cos(w*MAXGAIN),1.))/w
    return a.repeat(n)
def flatten(x):return x.reshape(-1,12,2)
def remove(x):
    return distort(x,-contrast(x))
def sign_features(x,a):
    """Feature map for a log-density ratio. Terms motivated by the log-amplitude increment model."""
    y=logr(x);T=y.mean(1)
    drift=11*np.einsum('ntj,t->nj',y,SLOPE)
    edge=y[:,-1]-y[:,0]
    center=y-T[:,None,:]-RAMP[None,:,None]*drift[:,None,:]
    noise=np.log(.002+(np.diff(center,axis=1)**2).mean(1))
    spread=np.log(.002+(center**2).mean(1))
    d=drift@DIR
    co=drift.sum(1)
    u=(a/.35)[:,None]
    powers=np.column_stack([T,noise,spread,co,a,d*d,co*co])
    cols=np.column_stack([np.ones(len(x)),drift,edge,T,noise,d[:,None]*powers,co[:,None]*powers,
          center[:,0],center[:,-1],(edge-drift)*noise,d*(noise[:,0]+noise[:,1])**2])
    return cols*u
def fit_sign(x,seed,reg=.01):
    """Balanced logistic regression at both signs from identical clean records; no extra paths."""
    rng=np.random.default_rng(seed)
    a=rng.uniform(.025,MAXGAIN,len(x))
    F=np.vstack([sign_features(distort(x,a),a),-sign_features(distort(x,-a),a)])
    scale=np.sqrt((F*F).mean(0))+.0001
    Z=F/scale
    b=np.zeros(F.shape[1])
    for _ in range(12):
        prob=expit(-Z@b)
        grad=reg*b-Z.T@prob/len(Z)
        H=Z.T@((prob*(1.-prob))[:,None]*Z)/len(Z)+reg*np.eye(len(b))
        update=np.linalg.solve(H,grad)
        b-=update
        if abs(update).max()<1.e-10:break
    if abs(grad).max()>1.e-7:raise ArithmeticError(abs(grad).max())
    return b/scale
def estimate_sign(x,a,p):
    return expit(sign_features(x,a)@p)
def train(seed,eps,lam,law='orbit5',n=3840,ridge_only=False):
    count=int(law[5:]) if law.startswith('orbit') else 1
    norm=normalizer(seed+50,eps,'slim')
    x=paths(n//count,seed+400,eps,lam,law)
    G=np.random.default_rng(seed+331)
    aug=G.uniform(-.55,.55,len(x))*(G.random(len(x))>.25)
    t0=time.perf_counter()
    osc=np.cos(FREQ*contrast(flatten(x))).mean()
    b=fit_sign(flatten(x),seed+332)
    models={};timers=[('calibration',time.perf_counter()-t0)]
    for label in ('clean','broad','invariant','matched'):
        t=time.perf_counter()
        if label=='clean':a=x
        elif label=='broad':a=distort(x,aug)
        elif label=='invariant':a=remove(flatten(x)).reshape(x.shape)
        else:a=distort(x,G.choice([-1.,1.],len(x))*.35)
        z=encode(a,kind='slim')
        models[label+'_ridge']=ridge(z,norm,law,reg=.1)
        if not ridge_only:models[label]=fit(z,norm,law,.3,seed+9000,steps=60,rows=480)
        timers.append((label,time.perf_counter()-t))
    return norm,models,b,osc,timers
def from_features(hf,norm,models,prefix):
    return {k[len(prefix):]:forward(hf,q,norm) for k,q in models.items() if k.startswith(prefix)}
def integrate(x,amp,trained,hard=False):
    norm,models,b,osc,_=trained
    a=np.broadcast_to(amp,(len(x),))
    prob=estimate_sign(x,a,b)
    m=from_features(representation(distort(x,-a),kind='slim'),norm,models,'clean')
    p=from_features(representation(distort(x,a),kind='slim'),norm,models,'clean')
    out={k:prob*m[k]+(1.-prob)*p[k] for k in p}
    if hard:
        out.update({'_hard'+k:np.where(prob>.5,m[k],p[k]) for k in p})
        out.update({'_equal'+k:(m[k]+p[k])*.5 for k in p})
        u=from_features(representation(distort(x,a*(1.-2.*prob)),kind='slim'),norm,models,'clean')
        out.update({'_mean'+k:v for k,v in u.items()})
    return out,prob
def output(x,n,trained,amp=None,ablate=False):
    norm,models,b,osc,_=trained
    hf=representation(x,kind='slim')
    out={k:forward(hf,m,norm) for k,m in models.items() if not k.startswith('invariant')}
    hf=representation(remove(x),kind='slim')
    out.update({'invariant'+k:v for k,v in from_features(hf,norm,models,'invariant').items()})
    a=estimate(x,n,osc)
    v,p=integrate(x,a,trained,ablate)
    out.update({'adapt'+k:u for k,u in v.items()})
    if amp is not None:
        v,q=integrate(x,amp,trained,False)
        out.update({'known'+k:u for k,u in v.items()})
    return out,a,p
def check():
    x=paths(512,301000000,.06,.5,'raw')[:,0]
    g=np.random.default_rng(301000111)
    u=g.choice([-1.,1.],len(x))*.35
    x1=distort(x,u)
    err=abs(contrast(x1)-contrast(x)-u).max()
    q=abs(remove(x)-remove(x1)).max()
    assert max(err,q)<1.e-10
    trained=train(301001000,.06,.5,'orbit5',n=960)
    out,a,p=output(x1,64,trained,.35,True)
    rot=np.exp(2j*np.pi*g.random((len(x1),1,2)))
    y,v,r=output(x1*rot,64,trained,.35,True)
    phase=(rot[:,0,1]*rot[:,0,0].conj()**2)**2
    e=max(abs(y[k]-phase*t).max()/(1.+abs(t).max()) for k,t in out.items())
    sig=max(abs(v-a).max(),abs(r-p).max())
    assert max(e,sig)<1.e-9
    # g and -g applied to every source make the empirical characteristic identity exact.
    m=np.cos(FREQ*contrast(x)).mean()
    z=np.concatenate([distort(x,.35),distort(x,-.35)])
    ex=abs(estimate(z,len(z),m)-.35).max()
    assert ex<1.e-10
    check=dict(equivariance=e,sign_invariance=sig,invariance=q,shift=err,amplitude=ex)
    record('gain_check',check);print(check)
if __name__=='__main__':check()
