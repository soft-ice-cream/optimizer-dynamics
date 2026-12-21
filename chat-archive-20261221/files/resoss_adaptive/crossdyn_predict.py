"""Single-model inference example. Input is [batch,16] complex observations only.
The demonstrator regenerates a held-out record for verification; posterior()
takes no latent parameter and uses no cached simulation data.
"""
from crossdyn_fit import *
from crossdyn_base import grid,energy
import crossdyn_quadrature as cq
from scipy.special import logsumexp,softmax

def coefficients(y,law,u=0):
    y=np.asarray(y)
    if y.ndim!=2 or y.shape[1]!=K or not np.iscomplexobj(y) or len(y)==0:
        raise ValueError('Expected a non-empty matrix of 16 complex demodulated observations per row')
    if law not in LAW or u<0 or u>=REPS:raise ValueError('Unknown model')
    cfg=restore(law,u)[MAIN]
    c=predict(ca.working(y,law),cfg)
    co=cq.likelihood(y,law)
    co[:,:,1]+=c[:,0,None]/AMP
    co[:,:,2]-=3.*c[:,1,None]/AMP**2
    return co

def posterior(y,law,u=0,points=None):
    """Return posterior means, central 90% intervals, and optional density curves."""
    co=coefficients(y,law,u)
    x,w=grid(64)
    logw=energy((x*AMP)[None,:],co)+w
    Z=logsumexp(logw,axis=1)
    mean=softmax(logw,axis=1)@(AMP*x)
    def quantile(alpha):
        lo=np.zeros(len(y));hi=np.ones(len(y))
        for _ in range(30):
            p=.5*(hi+lo)
            e=energy(AMP*((x+1.)*p[:,None]-1.),co)
            c=p*np.exp(logsumexp(e+w,axis=1)-Z)
            lo=np.where(c<alpha,p,lo);hi=np.where(c>=alpha,p,hi)
        return AMP*(lo+hi-1.)
    out=dict(mean=mean,lower=quantile(.05),upper=quantile(.95))
    if points is not None:
        p=np.atleast_1d(np.asarray(points,dtype=float))
        if p.ndim!=1 or not np.isfinite(p).all() or np.max(abs(p))>AMP:raise ValueError('Outside the prior')
        out.update(points=p,density=np.exp(energy(p[None,:],co)-Z[:,None])/(2.*AMP))
    return out

def check():
    from crossdyn import simulate
    rows=[]
    for j,law in enumerate(LAW):
        u=0
        s=seed(law,u)+20000
        d=draws(256,s)
        t=coupling(np.random.default_rng(s+1000).normal(size=256),AMP)[0]
        y=simulate(d,t,law)[0][:32]
        pred=posterior(y[:1],law,points=np.linspace(-1.,1.,513))
        vals=cq.score(t[:32],coefficients(y,law),order=96)
        filename=path(OUTPUTS,law,u)
        ref=load(filename)
        truth=ref['preview'][list(ref['names']).index(MAIN)]
        err=abs(vals-truth).max()
        area=np.trapezoid(pred['density'][0],pred['points'])
        row=dict(law=law,seed=s,theta=t[0],mean=pred['mean'][0],lo=pred['lower'][0],
                 hi=pred['upper'][0],identity_error=err,trapezoid=area)
        if err>1.e-7 or abs(pred['mean'][0]-vals[0,2])>1.e-8 or abs(area-1.)>.001:
            raise ArithmeticError('Deployment and held-out score disagree')
        rows.append(row)
        print(law,{key:round(float(v),6) for key,v in row.items() if key!='law'},flush=True)
    save('crossdyn_demo',rows)
if __name__=='__main__':check()
