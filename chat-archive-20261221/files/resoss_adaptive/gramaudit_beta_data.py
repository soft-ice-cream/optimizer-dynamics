"""Asymmetric-prior physical data and matched posterior controls.

No method-specific change is made to the physical path, training features
or readout Gram. Distinct control means are integrated before fitting.
"""
from common import np
from scipy.special import roots_jacobi
from functools import lru_cache
from slowpair import mix,proxy,AMP
from slowpair_netgrid import digital
from slowpair_head import components
from period_core import draws,njit
from gram_engine import simulate_one
from gram_sensor import gaussian
from gramaudit_sigma_check import statics
from gramaudit_orbit_beta import parameters,beta_chart,mirror_chart,iid_chart,normalized
from gramaudit_sigma_fit import FULL,student
from gramaudit_sigma_rb import sensor_energy,reflected_sigma


PRIORS=((2.,5.),(.7,1.8))
CASES=tuple((a,c,K,m,la)for a,c in PRIORS for K in (12,48)for m in (1,3)for la in (.03,1.))
METHODS=('matched','mirror','iid','binary','raw','dense')
REF=('prior','large')
MAIN=3180680000
PILOT=3180978000
TRAIN=256
TEST=512
BS=128
REPS=32


@lru_cache(None)
def rule(a,c,n):
    h,q=roots_jacobi(n,c-1.,a-1.)
    return h,q/q.sum()


@njit
def _mean(terms,nodes,weights,center):
    out=np.empty(len(terms))
    for i in range(len(terms)):
        mx=-1.e300
        tot=0.
        den=0.
        for j in range(terms.shape[1]):
            ll=terms[i,j,0]
            h=0.
            for k in range(2,8):h+=terms[i,j,k]
            prec=terms[i,j,1]
            if ll+abs(h)<mx-100.:continue
            for k in range(len(nodes)):
                x=nodes[k]
                z=ll+(h-.5*prec*x)*x
                if z>mx:
                    d=np.exp(mx-z)
                    tot*=d
                    den*=d
                    mx=z
                w=weights[k]*np.exp(z-mx)
                tot+=w*(x-center)
                den+=w
        out[i]=tot/den
    return out


def working(y,m,la,a,c,n=24,full=False):
    t,p=rule(a,c,n)
    z=components(y,m,la,**(FULL if full else {}))[0]
    u=2.*a/(a+c)-1.
    return _mean(z,t,p,u)+u


def physical(d,t,m,la):
    K=d[7].shape[1]
    return np.stack([simulate_one(d,m,u,la/K,False,False)[0]for u in t.T],axis=1)


def controls(frame,t,x,p,m,la,sigma,grid,center):
    obs,w,trend,b,r,R=frame
    e=mix.evidence(obs,w,trend,R,r,sigma**2,grid)
    return normalized(e,t,x,p,b*AMP,center)


def sample(case,W,n,seed,train=True,verify=False):
    a,c,K,m,la=case
    b=la/np.sqrt(K)
    center,v=parameters(a,c)
    center=2.*center-1.
    d=draws(n,K,m,seed)
    anchor=2.*np.random.default_rng(seed+1).beta(a,c,n)-1.
    t,p,x,w=beta_chart(anchor,a,c)
    assert np.max(abs(np.sum(p*(t-center),axis=1)))<1.e-10
    assert np.max(abs(np.sum(w*(x-center)**2,axis=1)-4.*v))<1.e-10
    y=physical(d,t,m,la)
    yflat=y.reshape(2*n,K,2)
    prior=working(yflat,m,la,a,c).reshape(n,2)
    feat=student(yflat,m,la,W)[0].reshape(n,2,-1)
    raw=np.sum(feat*((prior-t)*p/b)[:,:,None],axis=1)
    data=dict(t=t,prob=p,prior=prior,f=feat,raw=raw)
    if not train:
        data['large']=working(yflat,m,la,a,c,full=True).reshape(n,2)
    z=gaussian(d,m,la)[2]
    x0,latent=statics(d)
    # Use the positive member of the standard +/- constructor for
    # each non-symmetric physical branch. All branches have the same z.
    px=np.stack([proxy(x0,z,u,m,la)[0]for u in t.T],axis=1)
    f=student(px.reshape(2*n,K,2),m,la,W)[0].reshape(n,2,-1)
    frame=mix.frame(z,m,la/K,x=x0)
    grid=digital(latent[:,:2],d[5],latent[:,3],6)
    obs,sp,trend,_,rad,R=frame
    evidence=lambda s:mix.evidence(obs,sp,trend,R,rad,s**2,grid)
    e=evidence(d[6])
    post=lambda target,mass:normalized(e,t,target,mass,b*AMP,center)
    def calibrated(label):
        return raw-np.sum(f*((label-(t-center))*p/b)[:,:,None],axis=1)
    data['matched']=calibrated(post(x,w))
    def exact(order):
        nodes,prob=rule(a,c,order)
        return post(np.broadcast_to(nodes,(n,order)),np.broadcast_to(prob,(n,order)))
    if train:
        q,r,mx,mw=mirror_chart(anchor,a,c)
        other=2.*np.random.default_rng(seed+2).beta(a,c,n)-1.
        u,h,ix,iw=iid_chart(anchor,other,a,c)
        assert max(np.max(abs(k))for k in (q-t,r-p,u-t,h-p))<1.e-12
        data['mirror']=calibrated(post(mx,mw))
        data['iid']=calibrated(post(ix,iw))
        s=reflected_sigma(d[6],sensor_energy(d),K)
        ob=normalized(evidence(s),t,t,p,b*AMP,center)
        data['binary']=calibrated(.5*(post(t,p)+ob))
        data['dense']=calibrated(exact(24))
    if verify:
        data['prior_error']=np.max(abs(prior-working(yflat,m,la,a,c,n=48).reshape(n,2)))
        data['dense_error']=np.max(abs(exact(24)-exact(48)))
        if not train:
            refined=working(yflat,m,la,a,c,n=48,full=True).reshape(n,2)
            data['large_error']=np.max(abs(data['large']-refined))
        data['posterior_error']=np.max(abs(post(x,w)-controls(frame,t,x,w,m,la,d[6],grid,center)))
    return data


def assemble(case,W,seed,train):
    start=0 if train else 20
    count=TRAIN if train else TEST
    parts=[sample(case,W,BS,seed+start+5*j,train)for j in range(count//BS)]
    return {k:np.concatenate([d[k]for d in parts])for k in parts[0]}
