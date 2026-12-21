"""Adaptive tensor quadrature in the positive quadrant, summing the four sign images."""
from common import *
from scipy.special import roots_legendre,softmax,logsumexp,ndtr
from functools import lru_cache
import markov_periodic as task
from markov_periodic import TIME,SIG,S
@lru_cache(None)
def rule(order):
    a,b=roots_legendre(order)
    return .5*(1.+a),.5*b

def center(x):
    z=x[1:]-x[:-1]
    y=(x[:-1]+(.5-.5/S)*z)[:,::-1]*np.array([-1.,1.])
    n=TIME*(y*y).sum(0)
    u=(z*y).sum(0)/np.maximum(n,1.e-12)
    s=SIG/np.sqrt(np.maximum(n,1.e-12))
    # The prior density in |theta| includes exp(-u/2).
    return np.maximum(0.,u-.5*s*s),s
def axis(center,sd,order,stop=8.,span=1.,tail=False):
    ratio=np.array([-10.,-5.,-2.,0.,2.,5.,10.])*span
    mid=np.sqrt(np.maximum(0.,center+sd*ratio))
    extra=[1.,2.,3.,4.,5.,6.,7.,8.,9.] if tail else []
    b=np.unique(np.clip(np.r_[0.,mid,extra,stop],0.,stop))
    a,w=rule(order)
    t=(b[:-1,None]+np.diff(b)[:,None]*a).ravel()
    f=(np.diff(b)[:,None]*w).ravel()
    return t,np.log(f)+.5*np.log(2./np.pi)-.5*t*t

def nodes(x,order=9,stop=8.,span=1.,tail=False):
    u,s=center(x)
    a,p=axis(u[0],s[0],order,stop,span,tail)
    b,q=axis(u[1],s[1],order,stop,span,tail)
    t=np.column_stack([np.repeat(a,len(b)),np.tile(b,len(a))])
    return t,(p[:,None]+q[None,:]).ravel(),(len(a),len(b))

def compare(x,theta,order=9,stop=8.,span=1.,tail=False,cases=(0,1,2),details=False):
    t,prior,shape=nodes(x,order,stop,span,tail)
    full=np.vstack([theta,t])
    r={};v={}
    for k in cases:
        ll=task.evalgrid(x,full,k)
        z=logsumexp(ll[1:]+prior)
        logpost=ll[1:]-z
        q=np.exp(prior+logpost)
        l=ll[0]-z
        if k==0:ref=logpost;p=q;true=l
        kl=p@(ref-logpost)
        tv=.5*abs(p-q).sum()
        br=q@(t*t)
        mean=q@t
        var=q@((t-mean)**2)
        # Compare marginal posterior intervals and absolute-parameter calibration.
        cdf=q@(t<=np.abs(theta))
        r[k]=dict(gain=l,log_error=true-l,kl=kl,tv=tv,ideal=.5*(1.+tv),
                  norm=z,abs0=mean[0],abs1=mean[1],u=br[0],v=br[1],
                  mse=np.mean((mean-abs(theta))**2),postvar=var.mean(),
                  cdf1=cdf[0],cdf2=cdf[1])
        if details:v[k]=(logpost,q)
    return (r,t,prior,v,shape) if details else r
def sample(seed,n,T=100):return task.sample(seed,n,T)
def run(T,n=256):
    rows=[]
    t,x=sample(3500300000+10000*T,n,T)
    start=time.perf_counter()
    for i,(y,a)in enumerate(zip(x,t)):
        r=compare(y,a,cases=(0,1,2,3,4,5))
        for k,z in r.items():
            rows.append(dict(n=i,T=T,k=k,theta1=a[0],theta2=a[1],**z))
        if i in (0,9,49) or (i+1)%100==0:
            print(T,i+1,round(time.perf_counter()-start,3),flush=True)
    save(f'markov_reference_dev_{T}',rows)
    for k in range(6):
        q=[r for r in rows if r['k']==k]
        print(k,{l:round(np.mean([y[l]for y in q]),7)for l in ('gain','kl','tv','ideal','mse','postvar')})
def check():
    rows=[]
    for T in (1,10,100):
        t,x=sample(3500400300+10000*T,64,T)
        for i,(y,a)in enumerate(zip(x,t)):
            r=compare(y,a)
            u=compare(y,a,16,10.,.85,tail=True)
            for k in r:
                v={l:abs(r[k][l]-u[k][l]) for l in ('norm','kl','tv','abs0','abs1','u','v','gain','postvar')}
                rows.append(dict(T=T,i=i,k=k,**v))
        save('markov_quad_check',rows)
        print(T,{l:max(y[l]for y in rows if y['T']==T)for l in v},flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:run(*map(int,sys.argv[1:]))
