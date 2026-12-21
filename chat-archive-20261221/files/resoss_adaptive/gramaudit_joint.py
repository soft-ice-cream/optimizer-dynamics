"""Conditional reflections of sensor, thermal and clock scales.

A training trajectory is reused. Its scaled innovations must stay unchanged.
Changing a hidden thermal or clock amplitude requires a new *entire*
digitally shifted nuisance grid centred at that transformed prior draw.
"""
from common import np,save
from scipy.special import gammainc,gammaincc,gammaincinv,gammainccinv
from period_core import draws,S
from gram_engine import simulate_one
from gram_sensor import gaussian,mask
from gramaudit_sigma_rb import (sensor_energy,precision_quantile,reflected_sigma)


KEY=3180940000
LABELS=('original','S','H','SH','V','SV','HV','SHV')


def flip(x,energy,N,lo,hi,power,rank=None):
    # Uniform prior on x, precision x**(-power). For heat x=F, power=1.
    # For clocks x=v, power=2, with the common-clock noise counted once.
    a=.5*N-1./power
    z=.5*energy/x**power
    left=.5*energy/hi**power
    right=.5*energy/lo**power
    low=gammainc(a,left)
    high=gammaincc(a,right)
    if rank is None:
        p=gammainc(a,z)
        q=gammaincc(a,z)
        down=np.where(z<a,p-low,gammaincc(a,left)-q)
        up=np.where(z>=a,q-high,gammainc(a,right)-p)
    else:
        total=np.where(left>=a,gammaincc(a,left)-high,gammainc(a,right)-low)
        up=rank*total
        down=(1.-rank)*total
    if np.any(up+down<1.e-275):raise FloatingPointError('Posterior truncation')
    target=low+np.maximum(up,0.)
    tail=high+np.maximum(down,0.)
    y=np.where(target<=tail,gammaincinv(a,np.minimum(target,.5)),
               gammainccinv(a,np.minimum(tail,.5)))
    out=(.5*energy/np.clip(y,left,right))**(1./power)
    if not np.isfinite(out).all():raise FloatingPointError('Posterior quantile')
    return np.clip(out,lo,hi)


def transforms(d,rng=None):
    s,F,v=d[6],d[2],d[5][:,0]
    K=d[7].shape[1]
    N=K*S
    shared=mask(d)
    ES=sensor_energy(d)
    EF=F*np.sum(d[7]**2,axis=(1,3))
    EV=np.sum(d[8]**2,axis=(1,3))
    EV=v*v*(EV[:,0]+(~shared)*EV[:,1])
    rank=lambda shape:None if rng is None else rng.uniform(size=shape)
    sn=reflected_sigma(s,ES,K) if rng is None else precision_quantile(rank(s.shape),ES,K)
    Fn=flip(F,EF,N,.18,.75,1,rank(F.shape))
    vn=flip(v,EV,N*(2-shared.astype(int)),.5,1.75,2,rank(v.shape))
    return sn,Fn,vn


def replay(d,params,bits):
    s,F,v=params
    q=list(d)
    if bits&1:
        q[6]=s
        q[9]=d[9]*(d[6]/s)[:,None,:,None]
    if bits&2:
        q[2]=F
        q[7]=d[7]*np.sqrt(d[2]/F)[:,None,:,None]
    if bits&4:
        u=v/d[5][:,0]
        q[5]=d[5]*u[:,None]
        q[8]=d[8]/u[:,None,None,None]
    return tuple(q)


def parity():
    a=np.arange(8)[:,None]
    x=(a&a.T)
    H=np.ones((8,8))
    for j in (1,2,4):H[x&j!=0]*=-1.
    assert np.array_equal(H.T@H,8.*np.eye(8))
    return H


def check():
    from scipy.integrate import quad
    def rank(x,E,N,l,h,p):
        # Independent normalized CDF of x in the logarithmic coordinate.
        a=(.5*N-1./p)
        center=(.5*E/a)**(1./p)
        r=np.sqrt(a)
        b=max(-40.,r*np.log(l/center))
        t=min(45.,r*np.log(h/center))
        y=r*np.log(x/center)
        def f(v):
            u=v/r
            return np.exp(-a*(np.expm1(-p*u)+p*u))
        def fun(a0,b0):
            return quad(f,a0,b0,epsabs=1.e-13,epsrel=1.e-11,limit=200,
                        points=[0.]if a0<0.<b0 else None)[0]
        return fun(b,y)/fun(b,t)
    rows=[]
    for i,(K,m,la)in enumerate((K,m,la)for K in (12,48,192)
                               for m in (1,2,3)for la in (.03,1.,8.64)):
        seed=KEY+5*i
        d=draws(12,K,m,seed)
        t=np.random.default_rng(seed+1).uniform(-1.,1.,len(d[0]))
        rng=np.random.default_rng(seed+2)
        A=transforms(d)
        h0=gaussian(d,m,la)[2]
        y0=[simulate_one(d,m,u,la/K,False,False)[0]for u in (t,-t)]
        ref=0.
        for j in range(4):
            E=d[2][j,0]*np.sum(d[7][j,:,0]**2)
            h=lambda u:rank(u,E,K*S,.18,.75,1)
            ref=max(ref,abs(h(d[2][j,0])+h(A[1][j,0])-1.))
            z=int(not mask(d)[j])+1
            E=d[5][j,0]**2*np.sum(d[8][j,:,:z]**2)
            g=lambda u:rank(u,E,z*K*S,.5,1.75,2)
            ref=max(ref,abs(g(d[5][j,0])+g(A[2][j])-1.))
        for bits in range(1,9):
            params=A if bits<8 else transforms(d,rng)
            d1=replay(d,params,min(7,bits))
            assert np.array_equal(mask(d),mask(d1))
            proxy=np.max(abs(h0-gaussian(d1,m,la)[2]))
            true=max(np.max(abs(y-simulate_one(d1,m,u,la/K,False,False)[0]))
                     for u,y in zip((t,-t),y0))
            if bits<8:
                d2=replay(d1,transforms(d1),bits)
                restore=max(np.max(abs(d[k]-d2[k]))for k in (2,5,6,7,8,9))
            else:restore=0.
            assert max(proxy,true,ref,restore)<1.e-9,(i,bits,proxy,true,ref,restore)
            rows.append(dict(i=i,K=K,m=m,la=la,seed=seed,method=LABELS[bits]if bits<8 else 'iid',
                             reference=ref,original=true,proxy=proxy,restore=restore))
    save('gramaudit_joint_check',rows)
    print(len(rows),{k:max(v[k]for v in rows)for k in ('reference','original','proxy','restore')},flush=True)


if __name__=='__main__':check()
