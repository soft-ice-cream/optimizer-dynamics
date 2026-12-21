"""Exact finite-candidate conditional labels for the physical endpoint model.

One real transport anchor is hidden among proposals sampled conditional
only on Y. Bayes' rule gives its posterior index and then the exact sign
expectation in the unordered set. A pure proposal-only self-normalized
estimate would not have this conditional-unbiasedness guarantee.
"""
from common import np
from math import log
from scipy.special import softmax,xlogy
from period_core import quadrature
from posterior_gate import AMP
import ends_feedback as feedback
import ends_geo_bound_chart as chart

def replay(y,m,tau,x,slots,xi,clk,*,mode='free',strength=1.,cap=1.,width=1.,details=False):
    """Density at a common midpoint in innovation space, for both signs."""
    n,K=y.shape[:2]
    det=np.column_stack([np.zeros(n),slots[:,4]])
    speed=slots[:,5,None]*np.array([1.,m])
    shared=slots[:,6]>.5
    sig=slots[:,7:9].copy()
    d=(np.sqrt(2.)*x.real,-np.sqrt(2.)*x.imag,slots[:,:2].copy(),slots[:,2:4].copy(),
       det,speed,sig,xi,clk,np.zeros((n,K,2,2)))
    if not np.array_equal(feedback.mask(d),shared):raise ArithmeticError('Wrong clock dimension.')
    p=feedback.prep(d,m,tau,mode,width)
    xp,jp=feedback.initial(p,AMP)
    xn,jn=feedback.initial(p,-AMP)
    tiny=np.empty((1,1,1,1))
    f,b=feedback._both(xp,xn,np.zeros(n),*d[2:9],shared,m,tau,AMP,quadrature(m),
                feedback.ori.carriers(m),*feedback.fractions(m,'exact'),float(strength),
                True,True,True,False,tiny,tiny,float(cap))
    a=b[:,0]
    b0=-.5*AMP**2*b[:,1]
    # Subtract the midpoint clean prediction before squaring. The
    # resulting expression retains accuracy for very small sign gaps.
    z=(y-.5*(f[:,:,0]+f[:,:,1]))/sig[:,None,:]
    diff=.5*(f[:,:,0]-f[:,:,1])/sig[:,None,:]
    e=np.sum(abs(z)**2+abs(diff)**2,axis=(1,2))
    odd=.5*(jp-jn)+a+np.sum((diff.conj()*z).real,axis=(1,2))
    both=b0+.5*(jp+jn)-.5*e+np.logaddexp(odd,-odd)-log(2.)
    if not np.isfinite([both,odd]).all():raise ArithmeticError('Invalid physical likelihood.')
    result=dict(logdensity=both,sign=np.tanh(odd))
    if details:result.update(f=f,jp=jp,jn=jn,odd=odd,linear=a,energy=b[:,1])
    return result

def evaluate(state,owner,sample,**options):
    ok=sample['valid']
    n=len(ok)
    logw=sample['logbase'].copy()
    label=np.zeros(n)
    if ok.any():
        d=replay(state['y'][owner[ok]],state['m'],state['tau'],
               sample['x'][ok],sample['slots'][ok],sample['xi'][ok],sample['clk'][ok],**options)
        logw[ok]+=d['logdensity']
        label[ok]=d['sign']
    if not np.array_equal(np.isfinite(logw),ok):raise ArithmeticError('Invalid candidate weights.')
    return logw,label

def bank(data,m,tau,seed,*,count=8,pool=4,chunk=128,mode='free',strength=1.,cap=1.,
         width=1.,bins=24,floor=.02,guide='flat',truncate=True):
    """Plant one target, then generate independent multiple-try proposals.

    Use a teacher seed independent of the physical simulator. For unbiased
    evaluation retain the marginal weight M without normalizing it by batch.
    Index zero is placed first for convenience; downstream statistics must
    either be symmetric or condition explicitly on the planted index.
    """
    if guide in ('dual','center','tangent'):
        import ends_geo_bound_dual
        return ends_geo_bound_dual.bank(data,m,tau,seed,count=count,pool=pool,chunk=chunk,
               mode=mode,strength=strength,cap=cap,width=width,bins=bins,floor=floor,truncate=truncate,
               recenter={'dual':None,'center':1.,'tangent':(1,1.)}[guide])
    if count<1 or pool<1 or chunk<1:raise ValueError('Positive counts required.')
    rng=np.random.default_rng(seed)
    config=dict(mode=mode,strength=strength,cap=cap,width=width)
    b=feedback.bundle(data,m,tau,rng,details=True,**config)
    y,M,r=feedback.draw(b)
    n=len(M)
    state=chart.prepare(y,m,tau,bins=bins,floor=floor)
    owner=np.arange(n)
    truth=chart.planted(data,b)
    if guide=='flat':
        bridge_fn=chart.bridge
        kwargs={}
    elif guide in ('sequential','nonlinear'):
        from ends_geo_bound_flow import bridge as bridge_fn
        kwargs=dict(dynamic=guide=='nonlinear',truncate=truncate)
    else:raise ValueError('Unknown proposal guide.')
    current=bridge_fn(state,owner,rng,pool=pool,truth=truth,**kwargs)
    logw=np.empty((n,count))
    label=np.empty_like(logw)
    logw[:,0],label[:,0]=evaluate(state,owner,current,**config)
    check=abs(label[:,0]-r)
    if np.max(check)>1.e-7:raise ArithmeticError('Transport replay failed.')
    owner=np.repeat(np.arange(n),count-1)
    pos=np.tile(np.arange(1,count),n)
    bridge=0.
    for start in range(0,len(pos),chunk):
        j=slice(start,start+chunk)
        ix=owner[j]
        p=bridge_fn(state,ix,rng,pool=pool,**kwargs)
        logw[ix,pos[j]],label[ix,pos[j]]=evaluate(state,ix,p,**config)
        bridge=max(bridge,np.max(p['bridge_error']))
    return dict(y=y,M=M,logw=logw,label=label,raw=r,replay=check,bridge_error=bridge,
                anchor_sign=b['s'])

def posterior(b,count=None):
    x=b['logw'][:,:count];r=b['label'][:,:count]
    if x.shape[1]<1:raise ValueError('Empty candidate set.')
    pi=softmax(x,axis=1)
    return (pi*r).sum(1),pi

def labels(data,m,tau,seed,**options):
    """Return (Y, M, conditional sign). The student receives Y alone."""
    b=bank(data,m,tau,seed,**options)
    return b['y'],b['M'],posterior(b)[0]

def gain(r):
    r=np.clip(r,-1.,1.)
    return .5*(xlogy(1.+r,1.+r)+xlogy(1.-r,1.-r))

def reward(f,r):
    a=abs(f)
    x=np.empty_like(a)
    use=a<.5
    x[use]=np.log1p(2.*np.sinh(.5*f[use])**2)
    x[~use]=np.logaddexp(f[~use],-f[~use])-log(2.)
    return f*r-x

def omit(b,f,count=None,*,shrink=8.,strength=1.,clip=12.):
    """Observable predictor based on the proposals remaining after deletion.

    If the deleted row is the planted target, the rest are independently
    sampled using only Y. Averaging over the posterior index Rao-Blackwellizes
    the score of this randomized deployment algorithm.
    """
    x=b['logw'][:,:count];r=b['label'][:,:count]
    if x.shape[1]<2:return f[:,None].copy()
    pi=softmax(x,axis=1)
    rr=pi*r
    den=np.maximum(0.,1.-pi)
    num=rr.sum(1,keepdims=True)-rr
    sq=pi*pi
    ss=np.maximum(0.,sq.sum(1,keepdims=True)-sq)
    # Avoid 1 - pi_max cancellation when one point dominates.
    i=np.arange(len(f));j=x.argmax(1)
    z=x.copy();z[i,j]=-np.inf
    hi=np.max(z,axis=1)
    w=np.exp(z-np.where(np.isfinite(hi),hi,0.)[:,None])
    den[i,j]=w.sum(1)
    num[i,j]=(w*r).sum(1)
    ss[i,j]=(w*w).sum(1)
    ess=np.divide(den*den,ss,out=np.zeros_like(den),where=ss>0.)
    mean=np.divide(num,den,out=np.zeros_like(den),where=den>0.)
    rate=np.divide(ess,ess+shrink,out=np.zeros_like(ess),where=ess>0.)
    base=np.tanh(f)[:,None]
    pred=base+rate*strength*(mean-base)
    cand=np.arctanh(np.clip(pred,-np.tanh(clip),np.tanh(clip)))
    return np.where(den>0.,cand,f[:,None])

def scores(b,f,count=None,**options):
    r,pi=posterior(b,count)
    mass=b['M']
    alt=omit(b,f,count,**options)
    lower=reward(f,r)
    upper=gain(r)
    other=(pi*reward(alt,b['label'][:,:count])).sum(1)
    if np.min(upper-lower)<-1.e-10:raise ArithmeticError('Invalid KL gap.')
    return dict(upper=mass*upper,lower=mass*lower,loo=mass*other,gap=mass*(upper-lower),
                loo_gap=mass*(upper-other),ess=mass/(pi*pi).sum(1),stay=mass*pi[:,0],
                outside=1.-np.isfinite(b['logw'][:,1:count]).mean(1)if pi.shape[1]>1 else np.zeros(len(mass)))
