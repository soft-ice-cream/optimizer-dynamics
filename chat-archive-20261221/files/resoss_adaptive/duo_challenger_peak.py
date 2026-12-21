"""Post-hoc mechanism checks for the high-curvature tail of m=3. No neural fitting."""
from common import *
from duo_plan import AMP,K,TAU
import duo_obs as obs
import duo_challenger_base as base
from duo_challenger_study import clip
from duo_challenger_audit import force
import period_readout as pr
from period_shift import mask
def carrier(r,phi,m,bounded=False):
    psi=phi[:,1]-m*phi[:,0]
    coeff=2.**(-.5*(1.+m))
    amp=coeff*np.stack([m*r[:,0]**(m-1)*r[:,1],r[:,0]**m],1)
    out=amp*np.exp(1j*psi[:,None])
    out[:,0]=1j*out[:,0]
    out[:,1]=1j*out[:,1].conj()
    if bounded:
        # Use the same discrete carrier count as the physical simulator.
        i,k=np.where(np.sqrt(2.)*r.max(axis=1)>4.)
        if len(i):
            omega=np.arange(32)[:,None]*np.array([1.,m])[None,:]*(2.*np.pi/32)
            z=np.exp(1j*(omega[None]+phi[i,:,k][:,None,:]))
            x=np.sqrt(2.)*r[i,:,k][:,None,:]*z.real
            out[i,:,k]=1j/np.sqrt(2.)*(z.conj()*force(x,m)).mean(axis=1)
    return out
def chart(y,x,m):
    eps=TAU/K
    z=y.transpose(0,2,1)
    r,da,rm,_,_=obs.basis(y,m)
    phi=np.angle(z)
    var=x['even'][:,11:13]
    speed=x['even'][:,10]
    I=np.eye(K-1);N=np.eye(K-1,k=-1)+np.eye(K-1,k=1)
    W=(2.*I/3.+N/6.)
    Q=eps*pr.D*W+var[:,:,None,None]*(2.*I-N)
    a=np.diff(r,axis=-1)+eps*(pr.GAM*rm-.5*pr.D/rm)
    r2=rm[:,:,:,None]*rm[:,:,None,:]
    V=Q+np.array([1.,m*m])[None,:,None,None]*r2*(eps*speed[:,None,None,None]*W)
    dv=eps**2*1.3**2/3.
    V[:,1]+=dv*r2[:,1]
    R=Q/r2
    U=R[:,1]+m*m*R[:,0]+dv
    rel0=da[:,1]-m*da[:,0]
    rel=np.angle(np.exp(1j*rel0))
    return dict(Q=Q,V=V,U=U,a=a,r=r,da=da,rm=rm,phi=phi,rel=rel,rel0=rel0,speed=speed)
def law(ch,p,m,ca,cb,noisea=0.,noiseb=0.):
    eps=TAU/K
    n=len(p)
    Q,V,U,r,da=ch['Q'],ch['V'],ch['U'],ch['rm'],ch['da']
    I=np.eye(K-1)
    def variance(b):
        return (b[:,:, :,None]*I if np.ndim(b) else 0.)
    def proj(matrix,f,y):
        inv=np.linalg.solve(matrix,f[...,None])[...,0]
        return (inv*y).sum(-1),(inv*f).sum(-1)[:,:,None]*np.eye(2)
    s0,h0=proj(Q+variance(noisea),eps*ca.real,ch['a'])
    v0,g0=proj(V+variance(noisea),eps*ca.imag,da*r)
    if ca is cb and not np.ndim(noisea):s1,h1=s0,h0
    else:s1,h1=proj(Q+variance(noiseb),eps*cb.real,ch['a'])
    B=eps*(cb.imag/r).transpose(0,2,1).copy()
    B[:,:,0]*=-m
    if np.ndim(noiseb):
        var=(noiseb/r**2*np.array([[[m*m],[1.]]])).sum(1)
        U=U+var[:,:,None]*I
    inv=np.linalg.solve(U,B)
    v1=np.einsum('nki,nk->ni',inv,ch['rel'])
    g1=inv.transpose(0,2,1)@B
    return dict(s=np.stack([s0+v0,s1+v1],1),h=np.stack([h0+g0,h1+g1],1),p=p)
def gain(f,t):
    result=np.empty(len(t))
    for k,i in base.groups(f):
        u,w=base.nodes(k)
        c=base.coeff(base.pick(f,i))
        T=base.logparts(c,np.broadcast_to(u,(len(i),k)))
        z=base.logsumexp(T+np.log(w),axis=1)
        result[i]=base.raw(c,*(t[i]/AMP).T)-z
    return result
def latent(d,m):
    C=d[8]
    n,K=C.shape[:2];S=C.shape[3]
    h=TAU/(S*K)
    omega=h*d[4][:,None,:,None]+np.sqrt(h)*d[5][:,None,:,None]*C
    # Rotation occurs after the current sample. Keep the mean of all 16 sampled phases.
    phase=np.cumsum(omega,axis=3)-omega
    phase+=np.cumsum(omega.sum(3),axis=1)[:,:,:,None]-omega.sum(3)[:,:,:,None]
    return np.diff(phase[:,:,:,::2].mean(3),axis=1).transpose(0,2,1)
def probe(seed,m=3,n=256):
    import duo_physics as ph
    d=ph.draws(n,K,m,seed)
    t=np.random.default_rng(seed+500).uniform(-AMP,AMP,(n,2))
    y,aux=ph.labels(d,m,t,fast=True)
    x=obs.features(y,m)
    ch=chart(y,x,m);p=x['p']
    rm=ch['rm'];phi=ch['phi'];da=ch['da']
    phase=phi[:,:,:-1]+.5*da
    raw=carrier(rm,phase,m)
    working=law(ch,p,m,raw,raw)
    assert max(abs(working[k]-x[k]).max()for k in ('s','h'))<2.e-8
    gamma=(ch['rel']-ch['rel0'])
    wrap=phase.copy()
    wrap[:,1]+=.5*gamma
    unwrapped=carrier(rm,wrap,m)
    sat=carrier(rm,phase,m,True)
    satw=carrier(rm,wrap,m,True)
    both=mask(d)
    hemi=np.rint((latent(d,m)-da)/(2.*np.pi))
    oracle=carrier(rm,phase+np.pi*hemi,m)
    endpoint=carrier(ch['r'],phi,m)
    avg=.5*(endpoint[:,:,1:]+endpoint[:,:,:-1])
    # Conditional linear interpolation of radii and angles with Simpson quadrature.
    simpson=(2.*raw+avg)/3.
    simpsonw=(2.*unwrapped+avg)/3.
    # Direct bridge mean for independent angular driving, at fixed mid-radii.
    a,w=base.nodes(6)
    def bridge(delta,rate):
        V=rate[:,None,None]
        R=np.exp(-.125*V*(1.-a*a))*np.cos(.5*delta[:,:,None]*a)
        return R@w
    f0=bridge(ch['rel0'],2*m*m*ch['speed']*(TAU/K))
    f1=bridge(ch['rel'],np.zeros(n))
    # A separate nuisance variance proxy for the uncertainty of the phase over a cycle.
    # Average over both endpoint clocks, not over the unobserved physical parameter.
    def broadening(z,delta,rate):
        diff=np.abs(a[:,None]-a[None,:])*.5
        V=rate[:,None,None,None]
        kernel=np.exp(-.5*V*diff*(1.-diff))*np.cos(delta[:,:,None,None]*diff)
        total=np.einsum('nlij,i,j->nl',kernel,w,w)
        var=np.maximum(0.,total-bridge(delta,rate)**2)
        return (.5*AMP**2/3.)*(TAU/K)**2*abs(z)**2*var[:,None,:]
    noise=broadening(raw,ch['rel0'],2*m*m*ch['speed']*(TAU/K))
    ca=raw*f0[:,None,:];cb=unwrapped*f1[:,None,:]
    analytic=dict(plain=working,tempered=clip(working),bounded=law(ch,p,m,sat,sat),
          wrap=law(ch,p,m,raw,unwrapped),both=law(ch,p,m,sat,satw),
          endpoints=law(ch,p,m,avg,avg),simpson=law(ch,p,m,simpson,simpson),
          simpson_wrap=law(ch,p,m,simpson,simpsonw),bridge=law(ch,p,m,ca,cb),
          bridge_noise=law(ch,p,m,ca,cb,noise),
          known_turn=law(ch,p,m,oracle,oracle),known_clock=law(ch,both.astype(float),m,raw,raw),
          known_both=law(ch,both.astype(float),m,oracle,oracle))
    analytic['bounded_clip']=clip(analytic['bounded'])
    grade=np.maximum(np.linalg.eigvalsh(x['h']).max((1,2))*AMP**2,abs(x['s']).max((1,2))*AMP)
    hit=np.max(np.sqrt(2.)*rm,axis=(1,2))>4.
    info=dict(grade=grade,peak=aux['peak']>4.,observed=hit,aliased=(abs(gamma)>np.pi).any(1),
            turns=(abs(hemi)>.5).any((1,2)),shared=both,opposed=t[:,0]*t[:,1]<0.)
    info.update({k:gain(v,t)for k,v in analytic.items()})
    return info
def run():
    out=[]
    methods='plain tempered bounded wrap both endpoints simpson simpson_wrap bridge bridge_noise known_turn known_clock known_both bounded_clip'.split()
    probes='peak observed aliased turns shared opposed'.split()
    for u in range(8):
        block=[probe(2032000000+u*10000+j)for j in range(16)]
        bag={k:np.concatenate([v[k]for v in block])for k in block[0]}
        g=bag['grade']
        for sub,ix in [('all',g>=0.),('low',g<=24.),('high',g>24.),('extreme',g>100.)]:
            row=dict(block=u,sub=sub,n=int(ix.sum()),largest=g.max())
            if ix.sum():
                row.update({k:float(bag[k][ix].mean())for k in probes+methods})
            else:row.update({k:0. for k in probes+methods})
            out.append(row)
        print(u,int((g>24.).sum()),round(out[-2]['plain'],4),round(out[-2]['tempered'],4),round(out[-2]['bounded'],4),flush=True)
        save('duo_challenger_peak',out)
    res=[]
    for sub in ('all','low','high','extreme'):
        a=[r for r in out if r['sub']==sub]
        w=np.array([v['n']for v in a])
        for key in probes+methods:
            val=np.array([v[key]for v in a])
            ref=np.array([v['plain']for v in a])if key in methods else 0.
            d=val-ref
            x=np.average(d,weights=w)
            # Group-level delta approximation, not a binomial confidence interval.
            y,lo,hi=ci(x+(d-x)*w/w.mean())
            res.append(dict(sub=sub,n=w.sum(),key=key,value=np.average(val,weights=w),gap=y,lo=lo,hi=hi))
    save('duo_challenger_peak_summary',res)
if __name__=='__main__':run()
