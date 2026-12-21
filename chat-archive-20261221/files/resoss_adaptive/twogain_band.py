"""Observation-only initial-band term for the finite-memory two-gain model."""
from common import *
from duo_plan import K,TAU,AMP
from scipy.special import erfcx,ndtr
from duo_obs import basis
import period_readout as pr
LO=np.sqrt(.45);HI=np.sqrt(1.85)
def band_derivative(mu,s,velocity):
    a=(LO-mu)/s;b=(HI-mu)/s
    sign=np.where(a>=0.,1.,-1.)
    tail=(a>=0.)|(b<=0.)
    u=np.maximum(0.,np.where(a>=0.,a,-b))
    v=np.where(a>=0.,b,-a)
    w=np.exp(.5*(u-v)*(u+v))
    h=np.sqrt(np.pi/2.)*(erfcx(u/np.sqrt(2.))-w*erfcx(v/np.sqrt(2.)))
    z=1./np.where(tail,h,1.)
    p=np.sqrt(2.*np.pi)*(ndtr(b)-ndtr(a))
    p=np.where(tail,1.,p)
    A=np.where(tail,np.where(sign>0.,z,w*z),np.exp(-.5*a*a)/p)
    B=np.where(tail,np.where(sign>0.,w*z,z),np.exp(-.5*b*b)/p)
    norm=mu+s*(A-B)
    near=(LO*A-HI*B+s)/norm
    var=1.+(LO*a*A-HI*b*B+s*(A-B))/norm-near**2
    score=-velocity/s*near
    info=(velocity/s)**2*np.clip(1.-var,0.,1.)
    return score,info
def identify(y,x,m,*,tau=TAU,floor=0.,weight=1.):
    n,K=y.shape[:2];T=K-1
    eps=tau/K
    r,da,rm,fr,ft=basis(y,m,tau)
    r0=np.maximum(r[:,:,0],.2)
    unit=y[:,0]/np.maximum(abs(y[:,0]),1.e-12)
    phase=unit[:,1]*unit[:,0].conj()**m
    amp=2.**(-.5*(m+1))*np.column_stack([m*r0[:,0]**(m-1)*r0[:,1],r0[:,0]**m])
    v=amp*phase.imag[:,None]*np.array([[-1.,1.]])
    sig2=x['even'][:,11:13]+floor**2
    I=np.eye(T);off=np.eye(T,k=1)+np.eye(T,k=-1)
    Q=pr.D*eps*(2.*I/3.+off/6.)+sig2[:,:,None,None]*(2.*I-off)
    B=pr.D*eps/6.-sig2
    q=np.zeros_like(rm)
    q[:,:,0]=B
    h=np.linalg.solve(Q,q[...,None])[...,0]
    var=sig2+eps*pr.D/3.-h[:,:,0]*B
    slope=.5*eps*v-np.sum(h*(eps*fr),axis=2)
    diff=np.diff(r,axis=2)+eps*(pr.GAM*rm-.5*pr.D/rm)
    intercept=r[:,:,0]+.5*eps*(pr.GAM*r0-.5*pr.D/r0)-np.sum(h*diff,axis=2)
    score,info=band_derivative(intercept,np.sqrt(var),slope)
    return dict(band_s=score*weight,band_h=info*weight,
                band_r=intercept,band_var=var,band_v=slope)
def adjust(x,weight=1.):
    s=x['s']+weight*x['band_s'][:,None,:]
    h=x['h']+weight*np.eye(2)[None,None]*x['band_h'][:,None,:,None]
    return dict(x,s=s,h=h)
def features(y,m,*,floor=0.,weight=1.):
    from duo_challenger_bridge import features
    base=features(y,m)
    q=identify(y,base,m,floor=floor)
    return adjust(dict(base,**q),weight)
def dev():
    import twogain_data as data
    import duo_physics as ph
    import duo_challenger_base as base
    import duo_challenger_bridge as bridge
    from posterior_gate import AMP
    rows=[]
    for m,u in data.DEVS:
        s=data.seed(m,u,True)
        for train in (True,False):
            x=data.read(m,u,train)
            t=x['theta']
            b=s+(0 if train else 12000)
            y=np.concatenate([ph.labels(ph.draws(256,K,m,b+j),m,t[256*j:256*(j+1)],fast=True)[0]for j in range(len(t)//256)])
            p=x['y']
            q=identify(y,p,m)
            assert np.max(abs(bridge.features(y[:128],m)['s']-p['s'][:128]))<1.e-6
            q1=identify(y,p,m,floor=.04)
            data.dump(data.ROOT/'twogain_cache'/f'band_{m}_{u}_{int(train)}.npz',dict(**q,blur_s=q1['band_s'],blur_h=q1['band_h']))
            if train:continue
            def score(v):
                return base.prepare(v,t)['log']
            raw=score(p)
            for floor,d in ((0.,q),(.04,q1)):
                for k in (0.,.5,1.,1.5,-1.):
                    v=adjust(dict(p,**d),k)
                    # Reverse the linear direction without making a negative precision.
                    if k<0.:v['h']=adjust(dict(p,**d),-k)['h']
                    z=score(v)
                    rows.append(dict(m=m,u=u,floor=floor,weight=k,gain=z.mean(),delta=(z-raw).mean()))
        save('twogain_band_dev',rows)
        print(m,u,round(rows[-8]['delta'],5),flush=True)
if __name__=='__main__':dev()
