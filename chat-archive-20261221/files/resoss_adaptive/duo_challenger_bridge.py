"""Probe bounded averaged forces, phase bridges, and clock evidence with measured Y only.

This is an alternative working likelihood in the original parameterization.
The finite simulator is never changed. No hidden teacher quantity is used.
"""
from common import *
from duo_challenger_peak import chart,carrier,obs,law,gain,clip,AMP,TAU,K,pr
from scipy.special import expit,roots_hermitenorm,roots_legendre
from functools import lru_cache
@lru_cache(None)
def quad():
    z,w=roots_legendre(8)
    a,u=roots_hermitenorm(5)
    return .5*z,.5*w,a,u/np.sqrt(2.*np.pi)
def response(ch,m,shared,mixed=True,all_modes=True):
    r=ch['rm']
    z,w,a,u=quad()
    base=ch['phi'][:,:,:-1]+.5*ch['da']
    if shared:
        base[:,1]+=.5*(ch['rel']-ch['rel0'])
        delta=ch['rel']
        rate=np.zeros_like(delta)
    else:
        delta=ch['rel0']
        rate=2*m*m*(TAU/K)*ch['speed'][:,None]*np.ones_like(delta)
    # Only the first phase harmonic survives for the unsaturated potential.
    c=carrier(r,base,m,bounded=True)
    if not mixed:return c
    phase=np.exp(-.5*rate[:,:,None]*(.25-z*z))*np.cos(delta[:,:,None]*z)
    avg=c*(phase@w)[:,None,:]
    if not all_modes:return avg
    # Saturation creates higher harmonics. Integrate the bounded carrier
    # instead of assuming its phase dependence remains purely sinusoidal.
    ii,kk=np.where(r.max(1)*np.sqrt(2.)>4.)
    if not len(ii):return avg
    base1=base[ii,:,kk]
    rad=r[ii,:,kk]
    arg=delta[ii,kk,None,None]*z[:,None]+np.sqrt(rate[ii,kk,None,None]*(.25-z[:,None]**2))*a[None,:]
    theta=np.broadcast_to(base1[:,None,:],(len(ii),len(a)*len(z),2)).copy()
    theta[:,:,1]+=arg.reshape(len(ii),-1)
    rr=np.broadcast_to(rad[:,None,:],theta.shape).reshape(-1,2)
    v=carrier(rr[:,:,None],theta.reshape(-1,2,1),m,bounded=True)[:,:,0]
    avg[ii,:,kk]=np.einsum('nijk,i,j->nk',v.reshape(len(ii),len(z),len(a),2),w,u)
    return avg
def clock(ch,m,ca,cb):
    """Unwrap the relative phase only in the common-clock likelihood."""
    n,T=ch['rel'].shape
    eps=TAU/K
    eye=np.eye(T)
    w=(2.*eye/3.+(np.eye(T,k=1)+np.eye(T,k=-1))/6.)*eps
    r=ch['rm']
    V=ch['V']/(r[:,:,:,None]*r[:,:,None,:])
    cross=m*w*ch['speed'][:,None,None]
    values=[]
    for h,F in enumerate((ca,cb)):
        B=np.zeros((n,2*T,2*T))
        B[:,:T,:T]=V[:,0]
        B[:,T:,T:]=V[:,1]
        da=ch['da'].copy()
        if h==1:
            B[:,T:,:T]=cross
            B[:,:T,T:]=cross
            da[:,1]=m*da[:,0]+ch['rel']
        d=da.reshape(n,-1)
        A=(eps*F.imag/r)[:,:,:,None]*np.eye(2)[None,:,None,:]
        Z=np.concatenate([d[:,:,None],A.reshape(n,2*T,2)],axis=-1)
        # Cholesky gives both the quadratic forms and the log determinant.
        H=np.linalg.cholesky(B)
        f=np.linalg.solve(H,Z)
        gram=f.transpose(0,2,1)@f
        logp=-np.log(np.diagonal(H,axis1=1,axis2=2)).sum(1)-.5*gram[:,0,0]
        values.append((logp,gram[:,0,1:],gram[:,1:,1:]))
    d=np.clip(values[1][0]-values[0][0],-40.,40.)
    return d,values[1][1],values[1][2]
def all_forms(y,m,raw=None,single=False):
    if raw is None:raw=obs.features(y,m)
    ch=chart(y,raw,m)
    p=raw['p']
    ca=response(ch,m,False)
    cb=response(ch,m,True)
    a=law(ch,p,m,ca,cb)
    ll,st,H=clock(ch,m,ca,cb)
    # Correlation can be unreliable when the second phase wraps. Soften
    # approximate evidence as a separate explicit alternative.
    logit=np.log(p)-np.log1p(-p)
    soft=expit(.5*ll)
    blend=expit(.5*(ll+logit))
    full=dict(s=a['s'].copy(),h=a['h'].copy(),p=soft)
    B=TAU/K*cb.real
    w=np.linalg.solve(ch['Q'],B[...,None])[...,0]
    full['s'][:,1]=(w*ch['a']).sum(-1)+st
    full['h'][:,1]=np.eye(2)[None]*(w*B).sum(-1)[:,:,None]+H
    if single:
        return dict(raw,**full)
    old={k:raw[k]for k in ('s','h','p')}
    return dict(original=old,old_clip=clip(old),bridge=a,bridge_clip=clip(a),
        evidence=dict(a,p=expit(ll)),evidence_soft=dict(a,p=soft),evidence_blend=dict(a,p=blend),
        evidence_old=dict(old,p=soft),full=full,full_unit=dict(full,p=expit(ll)),full_clip=clip(full))
def features(y,m):
    """Return bridge-averaged force, tempered mode evidence and full tangent GLS.

    The odd/even features stay unchanged, so recalibration coefficients
    learned on the old analytical base should be retrained when switching.
    """
    return all_forms(y,m,single=True)
def dev():
    import duo_physics as ph
    rows=[]
    for m in (3,2,1):
        for u in range(3):
            scores={}
            for j in range(16):
                b=2033000000+m*100000+u*10000+j
                t=np.random.default_rng(b+500).uniform(-AMP,AMP,(256,2))
                y=ph.labels(ph.draws(256,K,m,b),m,t,fast=True)[0]
                combos=all_forms(y,m)
                for k,v in combos.items():
                    scores.setdefault(k,[]).append(gain(v,t))
            agg={k:np.concatenate(v)for k,v in scores.items()}
            for k,v in agg.items():
                rows.append(dict(m=m,u=u,key=k,n=len(v),gain=v.mean(),delta=(v-agg['old_clip']).mean(),
                              paired_se=(v-agg['old_clip']).std(ddof=1)/np.sqrt(len(v)),worst=v.min()))
            save('duo_challenger_bridge_dev',rows)
            print(m,u,*[(k,round(float(v.mean()),5))for k,v in agg.items()],flush=True)
if __name__=='__main__':dev()
