"""Two endpoint statistical experiments and a one-draw interpolation estimator."""
from common import *
from functools import lru_cache
from scipy.special import logsumexp,roots_legendre
from period_core import draws
from period_bounded import simulate
from efficiency_data import shape_stats
from duo_challenger_base import zint
import origin,origin_project,origin_minimum
import mixture_limit as mixture
import mixture_limit_block as latent
import mixture_limit_precision as sensor
from ends_features import extract,AMP
from period_store import dump,load

@lru_cache(None)
def rule(order):
    x,w=roots_legendre(order)
    return x,np.log(.5*w)
def moment(h,d,n=24):
    x,w=rule(n)
    return logsumexp(h[:,None]*x-.5*d[:,None]*x**2+w,axis=1)
def lognormal(h,d):
    if np.any(d<0) or not np.isfinite([h,d]).all():raise ValueError('invalid heat chart')
    out=np.empty_like(h)
    simple=(abs(h)+.5*d<4.)
    out[simple]=moment(h[simple],d[simple],16)
    hard=~simple
    if np.any(hard):
        if np.min(d[hard])<=0.:raise ArithmeticError('Bad heat ratio')
        out[hard]=zint(h[hard],d[hard])
    return out
def heat(d,q,m,t,tau):
    a=shape_stats(d[7],q,d[3],d[2],m,np.broadcast_to(t,(len(q),)).copy().astype(float),tau)
    return a[:,0],-a[:,1]
def ratio(H,D):
    h=H*AMP
    d=D*AMP**2
    logW=np.logaddexp(h,-h)-np.log(2.)-.5*d-lognormal(h,d)
    w=np.exp(logW)
    if not np.isfinite(w).all() or w.min()<=0.:raise ArithmeticError('Invalid curvature')
    return w
def train(d,m,t,tau,seed,extra=True):
    K=d[7].shape[1];n=len(t)
    y,q,u=simulate(d,m,t,tau)
    H,D=heat(d,q,m,t,tau)
    M=ratio(H,D)
    y2,ell=origin_project.labels(d,m,t,tau)
    if abs(y2-y).max()>1.e-9 or abs(H-D*t-ell['path']).max()>1.e-8:raise ArithmeticError
    v=sensor.control(d,y,m,t,tau)
    out=dict(path=ell['path'],heat=ell['heat'],joint=ell['joint'],origin=ell['origin'],
             sensor=ell['origin']+v,alice=M*np.tanh(AMP*H)/AMP)
    if extra:
        y3,ini=origin.labels(d,m,t,tau)
        assert abs(y3-y).max()<1.e-9
        out['frozen']=ini
        a=latent.proposal(d,y,m,t,seed,tau,pool=16)
        w=a['delta']
        l=origin_minimum.labels(d,m,t,tau)[1]
        out.update(combined=out['sensor']+w,reduced=l,full=l+v+w)
    if not np.isfinite(list(out.values())).all():raise ArithmeticError('Nonfinite targets')
    return dict(x=extract(y,m,tau),L=out,M=M,H=H,D=D,t=t)
def external(y,m,tau):
    f=mixture.distribution(y,m,tau,estimator='band',instant=False)
    a=f['logweights']-.5*AMP**2*f['information']
    s=AMP*f['score']
    return .5*(logsumexp(a+s,1)-logsumexp(a-s,1))
def endpoints(d,m,tau,features=True,external_test=False):
    p,qp,_=simulate(d,m,AMP,tau)
    a,qa,_=simulate(d,m,-AMP,tau)
    sensor=(d[9][:,:,:,0]+1j*d[9][:,:,:,1])*d[6][:,None,:]
    # Posterior class mean conditional on latent simulators except the sensor.
    # F+ and F- share the same Gaussian sensor noise only for paired integration.
    distance=(p-a)/d[6][:,None,:]
    noise=sensor/d[6][:,None,:]
    h=.5*(distance.conj()*noise).real.sum((1,2))
    shift=.25*(abs(distance)**2).sum((1,2))
    out=dict(sp=np.tanh(h+shift),sn=np.tanh(h-shift))
    if features:out.update(p=extract(p,m,tau),a=extract(a,m,tau))
    else:out.update(yp=p,yn=a)
    if external_test:out.update(mixp=external(p,m,tau),mixa=external(a,m,tau))
    else:
        out.update(hp=np.tanh(AMP*heat(d,qp,m,AMP,tau)[0]),
                   hn=np.tanh(AMP*heat(d,qa,m,-AMP,tau)[0]))
    return out
def stack(pieces):
    def pack(seq):
        if isinstance(seq[0],dict):return {k:pack([d[k]for d in seq])for k in seq[0]}
        return np.concatenate(seq,axis=0)
    return pack(pieces)
def batch(N,K,m,la,seed,test=False,extra=True,nmax=512):
    tau=la/K
    out=[]
    for j,i in enumerate(range(0,N,nmax)):
        n=min(nmax,N-i)
        key=seed+4*j
        d=draws(n,K,m,key)
        if test:
            out.append(endpoints(d,m,tau,external_test=True))
        else:
            t=np.random.default_rng(key+1).uniform(-AMP,AMP,n)
            z=np.where(np.random.default_rng(key+2).random(n)<.5,1.,-1.)
            out.append(dict(**train(d,m,t,tau,key+3,extra),**endpoints(d,m,tau),z=z))
    return stack(out)
def verify():
    rows=[]
    for m in (1,2,3):
        for K,la in ((12,.003),(12,.1),(12,1.),(48,.03),(48,.36)):
            tau=la/K
            seed=2100004000+10000*m+K*20+int(la*20)
            x=batch(512,K,m,la,seed)
            H,D=x['H'],x['D']
            err=abs(np.log(x['M'])-(np.logaddexp(AMP*H,-AMP*H)-np.log(2.)-.5*AMP**2*D-moment(AMP*H,AMP**2*D,128)))
            assert err.max()<1.e-10
            print(m,K,la,err.max(),flush=True)
            rows.append(dict(m=m,K=K,la=la,error=err.max(),Mmin=x['M'].min(),Mmax=x['M'].max(),
                         Mavg=x['M'].mean(),hmax=abs(AMP*H).max(),dmax=(AMP**2*D).max(),
                         b=np.sqrt(K)*tau,**{k:(u*u).mean()for k,u in x['L'].items()}))
    save('ends_check',rows)
def dev():
    for i,(K,m,la)in enumerate(DEVELOPMENT):
        for j in range(5):
            name=trial(i,j)
            if name.exists():continue
            start=time.perf_counter()
            data=batch(4096 if j==4 else 2048,K,m,la,2101000000+i*100000+j*2000,j==4)
            dump(name,data)
            print(i,K,m,la,j,round(time.perf_counter()-start,2),flush=True)
DEVELOPMENT=[(12,3,.03),(12,3,.1),(12,3,.36),(12,3,1.),(48,3,.1),(48,3,1.),
              (12,1,.03),(12,1,.36),(48,1,.1),(48,1,1.)]
def trial(i,j):return ROOT/'ends_cache'/f'dev_{i}_{j}.npz'
if __name__=='__main__':{'check':verify,'dev':dev}[sys.argv[1]]()
