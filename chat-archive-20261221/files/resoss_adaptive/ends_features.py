"""Observation-only low-frequency response features for a binary decision.

Y is a batch of two complex displacement envelopes. K and m are design data.
No simulator state, true clock or sensor variance is accepted by the API.
"""
from common import *
from functools import lru_cache
from scipy.fft import dct
from scipy.special import expit
from posterior_gate import AMP
@lru_cache(None)
def spectrum(K,L):
    j=np.arange(1,L+1)
    t=np.pi*j/(2*K)
    w=1./(4.*K*K*np.sin(t)**2)
    d=-2.*np.sqrt(2.)*w*np.cos(t)*(j%2)
    return w-1./(6.*K*K),d
def geometry(y,m,tau,L=7):
    n,K,_=y.shape
    if K<=L or m not in (1,2,3) or not np.iscomplexobj(y)or not np.isfinite(y).all():
        raise ValueError('Invalid two-mode observations')
    la=K*tau
    x=y.mean(1)
    x=x/np.maximum(1.,abs(x)/1.6)
    r=abs(x)
    e=x/np.maximum(1.e-10,r)
    z=dct(y,type=2,axis=1,norm='ortho',workers=1)[:,1:,:]*e[:,None,:].conj()
    R=1j*2.**(-.5*(m+1))*np.column_stack([m*x[:,0].conj()**(m-1)*x[:,1],x[:,0]**m])*e.conj()
    scale=r*np.array([[1.,m]])
    # Excise the largest slow-time modes for the sensor estimate.
    start=max(1,int(np.sqrt(K)))-1
    retained=z[:,start:]
    raw=(abs(retained)**2).mean(1)*.5
    sig2=np.clip(raw,.018**2,.16**2)
    D=.1375*.465
    V=(.5**2+.5*1.75+1.75**2)/3.
    w,d=spectrum(K,L)
    W=w[None,:,None]*la
    a=sig2[:,None,:]+D*W
    c=V*W
    p=scale[:,None,:]
    v=z[:,:L,:]
    # Three angular rules: independent, shared and prior-mean covariance.
    ang0=a+c*p*p
    invang=v.imag/ang0
    X=v.real/a
    wi=R[:,None,:]*d[None,:,None]
    radial=(wi.real*X).sum(1)
    ti=(wi.imag*invang).sum(1)
    both=ang0.prod(2)
    off=c[:,:,0]*scale.prod(1)[:,None]
    def gls(off):
        den=both-off*off
        t=(v.imag*ang0[:,:,::-1]-off[:,:,None]*v.imag[:,:,::-1])/den[:,:,None]
        f=(wi.imag*t).sum(1)
        evidence=-.5*(np.log(den/both)+np.sum(v.imag*(t-invang),2))
        return f,evidence
    ts,ratio=gls(off)
    tl,_=gls(.5*off)
    prob=expit(ratio.sum(1))
    mixed=(radial+ti*(1.-prob[:,None])+ts*prob[:,None]).sum(1)
    linear=(radial+tl).sum(1)
    extra=dict(unit=e,r=r,delta=la,x=x,z=z,R=R,scale=scale,raw=raw,v=v,sig2=sig2,d=d,w=w,a=a,
             D=D,V=V,ps=prob,radial=radial,ti=ti,ts=ts,tl=tl,evidence=ratio,linear=linear,mixed=mixed)
    return extra
def extract(y,m,tau,L=7):
    f=geometry(y,m,tau,L)
    z=f['z'];v=f['v']; r=f['r'];amp=f['R']
    n,K,_=y.shape
    s=np.sqrt(f['sig2']);d=f['d']
    stdev=s/np.sqrt(K)
    p=f['ps'][:,None]
    W=K*tau*f['w'][None,:,None]
    a=f['a']
    sr=f['radial'];ti=f['ti'];ts=f['ts'];tl=f['tl']
    # Velocity is odd under sign reversal of the high mode. Statistics used
    # to modulate its magnitude are invariant, including the even modes.
    kf=f['scale'];C=kf[:,None,:]**2*f['V']*W
    rad=v.real/np.sqrt(a)
    tan=v.imag/np.sqrt(a+C)
    vavg=tan.mean(1)
    rr=rad*rad
    ph=tan*tan
    log=lambda x:np.log(np.maximum(x,1.e-9))
    rhat=np.sqrt(f['raw'])
    rel=np.clip(log(rhat/s),-.8,.8)
    noise=np.mean(abs(z[:,1:,:])**2,axis=1)*.5
    d0=np.minimum(6.,(r-np.sqrt(.45))/stdev)
    d1=np.minimum(6.,(np.sqrt(1.85)-r)/stdev)
    boundary=np.logaddexp(0.,-1.6*d0)-np.logaddexp(0.,-1.6*d1)
    b=amp.real*np.sqrt(K*tau)/np.maximum(np.sqrt(.02*K*tau+f['sig2']),.01)
    first=amp[:,None,:].real*d[None,:1,None]*v[:,:1].real/a[:,:1]
    first=first[:,0]
    extra=f['evidence']
    amp0=abs(y[:,0]);amp1=abs(y[:,-1])
    o=np.column_stack([sr,ti,ts,p*(ts-ti),tl,first-sr,amp.real,amp.imag,boundary*b,
       sr*rel,(ti*(1.-p)+ts*p)*rel,sr*log(noise/f['sig2']),
       ((amp.real[:,None,:]*d[None,:,None]*rad)/(np.sqrt(a))).sum(1)*rr[:,0],
       ti*ph[:,0],(ts-ti)*p*(1.-p),amp.real*(amp1-amp0),amp.real*(r-.5/np.maximum(.3,r))])
    e=np.column_stack([log(f['sig2']),rel,r,log(1.+C[:,0]/a[:,0]),log(1.+W[:,0]/a[:,0]),p,
       np.clip(extra.sum(1),-12.,12.),np.clip(extra[:,:3],-12.,12.),rr[:,0],ph[:,0],
       np.mean(rr[:,1:],axis=1),np.mean(ph[:,1:],axis=1),tan[:,0].prod(1),tan[:,1].prod(1),
       log(noise/f['sig2']),boundary,amp1-amp0,log(np.var(abs(y),axis=1)+1.e-8)])
    return dict(odd=o,even=e,linear=f['linear'],mixed=f['mixed'])
def norm(x):
    return dict(mean=x['even'].mean(0),sd=np.maximum(1.e-5,x['even'].std(0)),
              width=np.sqrt(np.mean(x['odd']**2,axis=0)+1.e-7),scale=np.sqrt(np.mean(x['mixed']**2)+1.e-7))
def transform(x,cfg):
    return np.clip(x['odd']/cfg['width'],-8.,8.),np.clip((x['even']-cfg['mean'])/cfg['sd'],-5.,5.)
def test():
    import period_bounded as pb
    from period_core import draws
    import mixture_limit as mixture
    rows=[]
    for m in (1,2,3):
        for K in (12,24,96):
            tau=.1/K
            d=draws(256,K,m,2100000000+K+m*100)
            y=pb.simulate(d,m,.6,tau)[0]
            x=extract(y,m,tau)
            k=mixture.predict(y,m,tau,thermal=1,clock=1,estimator='band',modes=7,instant=False)
            q=mixture.predict(y,m,tau,flag='linear',estimator='band',modes=7,instant=False)
            w=extract(y*np.array([1.,-1.]),m,tau)
            err=dict(odd=np.max(abs(w['odd']+x['odd'])),even=np.max(abs(w['even']-x['even'])),
                avg=np.max(abs(q/(np.sqrt(K)*tau)-x['linear'])),
                mixed=np.max(abs(k/(np.sqrt(K)*tau)-x['mixed'])))
            print(m,K,err,flush=True)
            assert max(err.values())<1.e-8
            rows.append(dict(m=m,K=K,**err))
    save('ends_features_check',rows)
if __name__=='__main__':test()
