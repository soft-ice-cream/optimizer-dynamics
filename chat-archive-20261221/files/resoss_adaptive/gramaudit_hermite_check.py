"""Tests using direct densities and a finite law over first-layer pairs."""
from common import np,save
from scipy.special import roots_jacobi
from gramaudit_hermite import beta_moments,first_pair,corrected,geometry
from gramaudit_hermite_fast import hermite4,standard
from gramaudit_orbit_beta import normalized,beta_chart


KEY=3180982600
PRIORS=((1.,1.),(2.,5.),(.7,1.8),(5.,2.),(.5,.5))
ORDERS=(1,2,3,4)
A=.8


def discrete():
    # All anchors share a fixed observed y. Each grid has its own common
    # noise evaluated for the branch that would have produced this y.
    rng=np.random.default_rng(KEY)
    a=2.
    c=5.
    t,p=first_pair(2.*rng.beta(a,c,25)-1.,a,c)
    w=rng.uniform(.1,1.,len(t))
    w/=w.sum()
    mu=2.*a/(a+c)-1.
    m=np.asarray([np.sum(w[:,None]*p*(t-mu)**j)for j in range(8)])
    s=np.array([.6,1.,1.8])
    prior=np.array([.1,.2,.7])
    rows=[]
    for b in (.005,.1,1.,4.):
        for y in (-4.,-.5,0.,1.,5.):
            z=y-A*b*t
            lh=np.sum(np.exp(-.5*(z[:,:,None]/s)**2)*(prior/s),axis=-1)
            d=(p*lh).sum(1)
            num=(p*lh*(t-mu)).sum(1)/b
            exact=np.sum(w*num)
            values=[]
            for j in (0,1):
                v=z[:,j:j+1]
                e=np.stack([np.log(prior/s)-.5*(v/s)**2,v/s**2,np.broadcast_to(s**-2,(len(t),3))],axis=-1)
                q=corrected(e,t,p,mu,m,b,A,(1,2,3,4,5,6))
                values.append(np.stack([u[:,j]for u in q.values()]))
            h=np.max(abs(values[0]-values[1]))
            err=np.max(abs(np.sum(values[0]*(w*d),axis=1)-exact))
            assert h<1.e-8 and err<1.e-10,(h,err)
            rows.append(dict(seed=KEY,b=b,y=y,branch=h,expectation=err,
                             raw=np.ptp(values[0][0]),adjusted=np.ptp(values[0][4])))
    save('gramaudit_hermite_discrete',rows)
    print('fixed-observation identities',*(max(x[k]for x in rows)for k in ('branch','expectation')))


def gaussian(a,c,n,seed):
    rng=np.random.default_rng(seed)
    t=2.*rng.beta(a,c,n)-1.
    physical,p=first_pair(t,a,c)
    sd=np.array([.8,1.,1.5])
    v=np.array([.25,.5,.25])
    z=sd[rng.choice(len(sd),size=n,p=v)]*rng.normal(size=n)
    u=z[:,None]
    e=np.stack([np.log(v/sd)-.5*(u/sd)**2,u/sd**2,np.broadcast_to(sd**-2,(n,len(sd)))],axis=2)
    return t,physical,p,e


def main():
    rows=[]
    rates=[]
    dense=[]
    for j,(a,c) in enumerate(PRIORS):
        seed=KEY+10+j
        n=2048
        t,q,p,e=gaussian(a,c,n,seed)
        u,r,x,w=beta_chart(t,a,c)
        assert max(np.max(abs(q-u)),np.max(abs(r-p)))<1.e-11
        mu,m=beta_moments(a,c,9)
        z,v=roots_jacobi(64,c-1.,a-1.)
        v/=v.sum()
        exact=np.array([v@(z-mu)**k for k in range(len(m))])
        assert np.max(abs(exact-m))<1.e-11
        for b in (1.e-9,.001,.1,1.,4.,12.):
            h,D=corrected(e,q,p,mu,m,b,A,ORDERS,check=True)
            std=normalized(e,q,q,p,A*b,mu)/b
            f=hermite4(e,q,p,mu,m,b,A)
            g=standard(e,q,x,w,mu,b,A)
            compare=normalized(e,q,x,w,A*b,mu)/b
            top=max(u[-1].max()for u in geometry(e,q,p,mu,A*b))
            err0=np.max(abs(h[0]-std))
            err1=np.max(abs(h[4]-f))
            err2=np.max(abs(g-compare))
            assert max(err0,err1,err2)<1.e-9,(a,b,err0,err1,err2)
            prob=mu+b*h[4]
            rows.append(dict(a=a,c=c,b=b,n=n,seed=seed,base=err0,fast=err1,
                             standard=err2,jensen=top,floor=np.mean(D[4]<1.),
                             outside=np.mean(abs(prob)>1.),maxabs=np.max(abs(prob))))
        group=[]
        for b in (.2,.1,.05,.025,.0125,.00625):
            full=normalized(e,q,np.broadcast_to(z,(n,len(z))),
                            np.broadcast_to(v,(n,len(v))),A*b,mu)/b
            h=corrected(e,q,p,mu,m,b,A,ORDERS)
            h['four']=normalized(e,q,x,w,A*b,mu)/b
            for k,y in h.items():
                diff=y-full
                one=np.sqrt(np.sum(p*diff*diff)/n)
                avg=np.sqrt(np.mean(np.sum(diff*p,axis=1)**2))
                group.append(dict(a=a,c=c,n=n,seed=seed,b=b,order=k,rms=one,average=avg))
        dense+=group
        for k in h:
            z0=[u for u in group if u['order']==k]
            col=lambda k:np.array([r[k]for r in z0])
            x0=np.log(col('b')[-4:])
            r0=np.polyfit(x0,np.log(col('rms')[-4:]),1)[0]
            r1=np.polyfit(x0,np.log(col('average')[-4:]),1)[0]
            rates.append(dict(a=a,c=c,n=n,seed=seed,order=k,one=r0,pair=r1,
                              low=col('rms')[-1],high=col('rms')[0]))
        print(a,c,[(v['order'],round(v['one'],4))for v in rates[-6:]],flush=True)
    save('gramaudit_hermite_check',rows)
    save('gramaudit_hermite_rate',dense)
    save('gramaudit_hermite_slope',rates)


if __name__=='__main__':
    discrete()
    main()
