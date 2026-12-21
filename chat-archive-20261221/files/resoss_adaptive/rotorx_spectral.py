"""A competitive frozen harmonic model with no learned parameters.

Integrate complex amplitudes and noise variances first. Integrate both
frequencies on a uniform circle including every alias of the shared clock.
"""
from rotorx_core import *
from scipy.special import i0e,i1e,roots_genlaguerre,logsumexp,softmax
from functools import lru_cache

@lru_cache(None)
def circle(N):
    return 2.*np.pi*np.arange(N)/N
@lru_cache(None)
def rtable(n,order=24):
    x,w=roots_genlaguerre(order,n-1.)
    levels=np.geomspace(1.e-10,1.e6,3001)
    a=levels[:,None]*x*.5
    vals=np.sqrt(np.pi*.5*a)*(i0e(a)+i1e(a))@(w/w.sum())
    return np.r_[0.,levels],np.r_[0.,vals]
def regression(z,n,energy,h,order=24):
    # z is the projection sum onto exp(i t omega). h=prior precision.
    root=abs(z)**2/(n+h)
    loss=np.maximum(energy-root,energy*1.e-10)
    rel=loss/np.maximum(energy,1.e-60)
    logl=-n*np.log(np.maximum(rel,1.e-60))
    ratio=root/((n+h+1.)*np.maximum(loss,1.e-60))
    return np.where(energy>0.,logl,0.),unit(z)*np.interp(ratio,*rtable(n,order))
def assignment(px,m):
    # Push the normalized discrete posterior through omega -> m omega.
    n,N=px.shape
    g=np.gcd(m,N)
    out=np.zeros_like(px)
    out[:,(m*np.arange(N//g))%N]=px.reshape(n,g,N//g).sum(1)
    return out
def profile(px,m):
    return np.fft.rfft(assignment(px,m),axis=-1)
def smooth(px,m,sigma):
    N=px.shape[1]
    if sigma==0:return assignment(px,m)
    # Wrapped normal convolution on the circle. Clamping avoids a negative
    # probability from roundoff at nearly impossible support. The exact
    # point-mass and independent alternatives do not need this truncation.
    w=profile(px,m)
    s=sigma*np.arange(w.shape[-1])
    y=np.fft.irfft(w*np.exp(-.5*s*s),n=N,axis=-1)
    return np.maximum(y,1.e-28)
def predictive(history,ref,m,N=1024,h=.08,sigmas=(0.,.05,.25),temperature=1.,order=24):
    if N<64 or m not in (2,3,4)or h<=0. or ref.shape!=(len(history),len(T)):raise ValueError
    x,y=history.transpose(2,0,1)
    n=len(x)
    ex=(abs(x)**2).sum(1,keepdims=True)
    ey=(abs(y)**2).sum(1,keepdims=True)
    fx=np.fft.fft(x,n=N)
    fy=np.fft.fft(y,n=N)
    logy,cc=regression(fy,H,ey,h,order)
    logx=regression(fx,H,ex,h,order)[0]
    w=circle(N)
    unitw=char(w)
    py=softmax(logy/temperature,axis=-1)
    px=softmax(logx/temperature,axis=-1)
    mx=px@unitw
    my=py@unitw
    logshared=(logx+logy[:,(m*np.arange(N))%N])/temperature
    joint=softmax(logshared,axis=1)
    ms=joint@unitw
    result=dict(wx=np.angle(mx),wy=np.angle(my),quality_x=abs(mx),quality_y=abs(my),
                ws=np.angle(ms),quality_s=abs(ms),map_s=w[np.argmax(joint,axis=1)])
    def add(k,v):
        result.setdefault(k,[]).append(v)
    for q,t in enumerate(T):
        phase=char(w*t)
        xt=ref[:,q,None]
        l=regression(fx+xt*phase.conj(),H+1,ex+abs(xt)**2,h,order)[0]/temperature
        p=softmax(l,axis=-1)
        cm=cc*phase
        add('independent',(cm*py).sum(1))
        for j,s in enumerate(sigmas):
            obs=smooth(p,m,s)
            # The latent x grid is discrete, so the strict clock only visits
            # a subset of frequencies when m shares a factor with N.
            logp=logy/temperature + np.log(np.maximum(obs,1.e-300))
            if s==0:logp=np.where(obs>0,logp,-np.inf)
            score=logsumexp(logp,axis=-1)-logsumexp(logy/temperature,axis=-1)+np.log(N)
            weight=softmax(logp,axis=-1)
            add('spectral'+str(j),(cm*weight).sum(1))
            add('match'+str(j),score)
    for k,v in list(result.items()):
        if isinstance(v,list):result[k]=np.stack(v,-1)
        if not np.isfinite(result[k]).all():raise ArithmeticError(k)
    return result
def develop():
    d=data('dev2',True)
    H0=d['hist'];ref=d['ref']
    rows=[]
    for h,temp in [(.08,1.),(.01,1.),(.35,1.),(1.,1.),(.08,2.),(.08,4.)]:
        start=time.perf_counter()
        a=mixed([predictive(H0[j],ref[j],2,h=h,temperature=temp)for j in parts(len(ref))])
        sec=time.perf_counter()-start
        rows.append(dict(h=h,temp=temp,sec=sec,**{k:risk(d,v)for k,v in a.items()if np.iscomplexobj(v)}))
        print(rows[-1])
    write('dev_spectral',rows)
if __name__=='__main__':develop()
