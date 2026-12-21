"""Learn a low-dimensional correction of marginal star potentials using synthetic labels.
The conditional likelihood of each edge given other edges is exact for the
working factor graph. Deployment marginalizes the other edges using BP.
"""
from graphchallenge_response import *
from scipy.special import expit
import node_physics
def context(y):
    g=observations_geom(y)
    r=g['radius']
    sigma=np.sqrt(g['noise'])
    speed=np.sqrt((g['da']**2).mean(-1))
    dr=g['dr']
    # All channels are invariant to time-independent phase shifts at each node.
    return np.stack([np.log(r.mean(-1)),np.log(sigma),np.log(speed+.01),
              np.log(dr.std(-1)+.01),np.log(r.std(-1)+.01),dr.mean(-1),
              np.abs(g['da'].mean(-1)),r.min(-1),sigma*speed],-1)
def terms(F,anchor=1.):
    """Return each channel's star potential and its first derivative in the
    common coupling. Offsets independent of assignment are removed.
    """
    n=F.shape[1]
    bits=pairs(n)[2]
    z=np.column_stack([np.ones(len(bits)),bits*anchor])
    # For quadratic M, the derivative =2/anchor*(x'Mx-M[0,:]x).
    W=np.einsum('...ij,lj,li->...l',F,z,z,optimize=True)
    grad=2./anchor*(W-F[...,0,:]@z.T)
    u=logsumexp(W,axis=-2)
    du=(softmax(W,axis=-2)*grad).sum(axis=-2)
    feat=np.concatenate([u-u[...,:1],du],axis=-2).swapaxes(-1,-2)
    return feat
def centered(q,cfg):
    d=np.clip((q-cfg['mean'])/cfg['sd'],-4.,4.)
    if cfg['mode']=='one':d=d[...,:0]
    if cfg['mode']=='few':d=d[...,:3]
    return np.concatenate([np.ones((*d.shape[:2],1)),d],-1)
def training(y,A,cal,anchor=1.):
    b,n=y.shape[:2]
    nbr=pairs(n)[0]
    rows=np.arange(n)[:,None]
    bits=1<<np.arange(n-1)
    index=(A[:,rows,nbr].astype(int)*bits).sum(-1)
    minus=index[:,:,None]&(~bits)
    plus=index[:,:,None]|bits
    u=np.arange(b)[:,None,None]
    # Compute just the differences of sufficient statistics for each edge.
    H=np.concatenate([terms(factors(y[i:i+96],cal),anchor)for i in range(0,len(y),96)])
    delta=H[u,rows,plus]-H[u,rows,minus]
    return context(y),delta,A[:,*np.triu_indices(n,1)]
def solve_l2(X,y,offset,ridge,steps=16):
    # Convex ridge logistic regression, centred at the nominal physics model.
    p=np.zeros(X.shape[1])
    X=np.ascontiguousarray(X)
    T=X.T/len(y)
    eye=ridge*np.eye(len(p))
    def loss(w):
        h=offset+X@w
        return np.logaddexp(0.,h*(1.-2.*y)).mean()+.5*ridge*(w@w)
    old=loss(p)
    for j in range(steps):
        s=expit(offset+X@p)
        g=T@(s-y)+ridge*p
        if np.max(abs(g))<1.e-9:break
        h=T@((s*(1.-s))[:,None]*X)+eye
        d=np.linalg.solve(h,g)
        for k in range(20):
            v=p-d*2.**(-k)
            val=loss(v)
            if val<=old+1.e-14:
                p=v;old=val
                break
        else:raise ArithmeticError('Newton line search')
    return p,loss(p)
def learn(data,mode='full',ridge=.1,anchor=1.):
    q,delta,target=data
    n=q.shape[1]
    cfg=dict(mean=q.mean((0,1)),sd=np.maximum(q.std((0,1)),1.e-8),mode=mode,anchor=anchor)
    x=centered(q,cfg)
    i,j=np.triu_indices(n,1)
    a=x[:,i,:,None]*delta[:,i,j-1,None,:]+x[:,j,:,None]*delta[:,j,i,None,:]
    baseline=a[:,:,0,:2].sum(-1).ravel()
    coef,loss=solve_l2(a.reshape(target.size,-1),target.ravel(),baseline,ridge)
    cfg.update(weight=coef.reshape(x.shape[2],4),loss=loss)
    return cfg
def predict_learned(y,cal,cfg,cache=None):
    x=centered(context(y),cfg)
    coeff=x@cfg['weight']
    coeff[...,:2]+=1.
    h=terms(factors(y,cal),cfg['anchor']) if cache is None else cache
    return fastbp((h*coeff[:,:,None,:]).sum(-1),y.shape[1])
def synthetic(tr,cal,seed,mode='post'):
    # Graph labels and replay random numbers are independent of free histories.
    labels=node_physics.bernoulli(len(tr),tr.shape[1],seed)
    shifts=observed_shifts(tr,cal,seed+1,mode)
    wave=replay.replay(tr,labels,DT,1.,'known',clock=shifts,gamma=cal['gamma']/DT,wave=True)
    return wave,labels
def train(tr,cal,seed,*,clock='post',mode='full',ridge=.1,anchor=1.):
    y,A=synthetic(tr,cal,seed,clock)
    return learn(training(y,A,cal,anchor),mode,ridge,anchor)
def dev():
    rows=[]
    for i in (3,1,2,0):
        tic=time.perf_counter()
        tr,y,t=observations(i,start=1884500000)
        cal=calibration(tr)
        # Precompute test feature arrays. They are never supplied to fitting.
        H=np.concatenate([terms(factors(y[j:j+96],cal))for j in range(0,len(y),96)])
        p=fastbp(H[...,:2].sum(-1),y.shape[1])
        a=apply(y,lambda x:infer(x,cal,.94),batch=128)
        for k,s in [('baseline',p),('scaled',a)]:
            rows.append(dict(i=i,key=k,mode='',ridge=0.,**metric(t,s)))
        for clock in ('post','phase','mean','nominal'):
            z,labels=synthetic(tr,cal,1884800000+i*100,clock)
            data=training(z,labels,cal)
            for mode in ('one','few','full'):
                for ridge in (.01,.1,.5):
                    cfg=learn(data,mode,ridge)
                    score=predict_learned(y,cal,cfg,cache=H)
                    rows.append(dict(i=i,key=clock,mode=mode,ridge=ridge,**metric(t,score)))
        print(i,round(time.perf_counter()-tic,2),[(r['key'],r['mode'],r['ridge'],round(float(r['loss']),6))
             for r in rows if r['i']==i and (r['key'] in ('baseline','scaled','post')or r['mode']=='full'and r['ridge']==.1)],flush=True)
        save('graphchallenge_residual_dev',rows)
if __name__=='__main__':dev()
