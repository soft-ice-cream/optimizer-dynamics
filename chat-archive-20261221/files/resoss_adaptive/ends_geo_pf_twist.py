"""Static multiple-try tilts for the exact smoothed bridge."""
from common import np
from math import log
from scipy.special import logsumexp,softmax
from period_core import S
from ends_geo_pf_smooth import chart,flow,dual,anchor,FULL,_initial
from ends_geo_pf_local import _evaluate

def tilt(state,owner,rng,pool,*,law='mixture',power=1.,truth=None):
    n=len(owner)
    ids=np.repeat(owner,pool)
    hist=state['hist'][ids]
    a=chart._draw(hist,rng)
    if truth is not None:a[::pool]=truth
    p=state['p']
    z=dual._both_evidence(ids,a,p['obs'],p['r'],*state['G'],state['eps'])
    total=logsumexp(z,axis=1)
    if law=='mixture':t=total
    elif law=='positive':t=z[:,0]
    elif law=='geometric':t=z.mean(1)
    elif law=='middle':t=.5*(total+z[:,0])
    else:raise ValueError('Unknown static tilt.')
    u=power*t
    d=chart._prior_over_proposal(hist,a[:,7:])
    score=(u+d).reshape(n,pool)
    Z=logsumexp(score,axis=1)-log(2.*pool)
    if truth is not None:idx=np.zeros(n,int)
    else:
        prob=softmax(score,axis=1)
        idx=(prob.cumsum(1)<rng.random((n,1))).sum(1).clip(0,pool-1)
    j=np.arange(n)*pool+idx
    return a[j],Z+total[j]-u[j]

def particles(state,rng,*,truth=None,count=9,pool=16,law='mixture',power=1.,
              schedule=FULL,**opts):
    n,K=state['p']['obs'].shape[:2]
    if count<1 or pool<1:raise ValueError('Positive counts required.')
    w=np.empty((n,count));r=np.empty_like(w)
    config=dict(law=law,power=power)
    start=0
    if truth is not None:
        side=(truth['s']<0.).astype(int)
        a,r[:,0],ref=_evaluate(state,np.arange(n),truth['slots'],side,truth['xi'],truth['clk'],rng,
                               truth=truth['x'],schedule=schedule,**opts)
        _,Z=tilt(state,np.arange(n),rng,pool,truth=ref[0],**config)
        w[:,0]=a+Z
        start=1
    if count>start:
        owner=np.repeat(np.arange(n),count-start)
        h,A=tilt(state,owner,rng,pool,**config)
        X=rng.standard_normal((len(owner),K,2,S));C=rng.standard_normal(X.shape)
        b,t,_=_evaluate(state,owner,h,np.zeros(len(owner),int),X,C,rng,schedule=schedule,**opts)
        w[:,start:]=(b+A).reshape(n,count-start)
        r[:,start:]=t.reshape(n,count-start)
    prob=softmax(w,axis=1)
    if not np.isfinite([r,prob]).all():raise ArithmeticError('Invalid tilted mixture.')
    return dict(raw=r[:,0],signs=r,weights=prob,logw=w,label=(prob*r).sum(1),
                neff=1./(prob*prob).sum(1),static_anchor=prob[:,0])

def bank(data,m,tau,seed,*,chunk=16,bins=24,floor=.02,mode='prior',**options):
    if chunk<1:raise ValueError('Positive chunk size required.')
    rng=np.random.default_rng(seed)
    y,M,truth,old=anchor(data,m,tau,rng,mode)
    out=[]
    for start in range(0,len(M),chunk):
        sl=slice(start,start+chunk)
        state=chart.prepare(y[sl],m,tau,bins=bins,floor=floor)
        out.append(particles(state,rng,truth={k:v[sl]for k,v in truth.items()},**options))
    d={k:np.concatenate([row[k]for row in out])for k in out[0]}
    d.update(y=y,M=M,anchor_sign=truth['s'],old=old)
    return d

def labels(data,m,tau,seed,**options):
    b=bank(data,m,tau,seed,**options)
    return b['y'],b['M'],b['label']
