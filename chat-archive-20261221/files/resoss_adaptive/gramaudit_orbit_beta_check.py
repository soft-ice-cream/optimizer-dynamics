"""Independent Beta chart tests, marginal laws and skew calibration biases."""
from common import np,save
from scipy.special import roots_jacobi,roots_hermitenorm,betaln,betainc
from gramaudit_orbit_beta import (parameters,beta_chart,mirror_chart,iid_chart,normalized)
from gramaudit_orbit import four

KEY=3180977800
PRIORS=((1.,1.),(2.,5.),(5.,2.),(.7,1.8),(.5,.5),(1.5,1.5),(3.,8.),(.4,.6))


def quadrature(a,b,n=256):
    # Integrate over the original X, using power maps at endpoints.
    # Branch switches are at the maximum deficit and at the prior mean.
    from scipy.optimize import brentq
    from gramaudit_orbit_beta import _radii
    mu,v=parameters(a,b)
    f=lambda r:np.prod(_radii(r,mu))-v
    r=brentq(f,0.,80./min(mu,1.-mu),xtol=1.e-14)
    u,w=_radii(r,mu)
    cuts=[0.,mu-u,mu,mu+w,1.]
    x,p=[],[]
    for l,q in zip(cuts[:-1],cuts[1:]):
        deg=2
        gamma=(deg*a-1. if l==0. else deg*b-1. if q==1. else 0.)
        z,h=roots_jacobi(n,0.,gamma)
        h=h/2.**(gamma+1.)
        t=.5*(1.+z)
        if l==0.:
            y=q*t**deg
            density=deg*q**a*np.exp((b-1.)*np.log1p(-y)-betaln(a,b))
        elif q==1.:
            y=1.-(1.-l)*t**deg
            density=deg*(1.-l)**b*np.exp((a-1.)*np.log(y)-betaln(a,b))
        else:
            y=l+(q-l)*t
            density=(q-l)*np.exp((a-1.)*np.log(y)+(b-1.)*np.log1p(-y)-betaln(a,b))
        x.append(y)
        p.append(density*h)
    x=np.concatenate(x)
    p=np.concatenate(p)
    return 2.*x-1.,p/p.sum()


def check():
    rows=[]
    integ=[]
    for i,(a,b)in enumerate(PRIORS):
        mu,v=parameters(a,b)
        center=2.*mu-1.
        v=4.*v
        rng=np.random.default_rng(KEY+i)
        n=2048
        t=2.*rng.beta(a,b,n)-1.
        q,w,x,p=beta_chart(t,a,b)
        y,r,z,s=mirror_chart(t,a,b)
        other=2.*rng.beta(a,b,n)-1.
        qi,wi,zi,si=iid_chart(t,other,a,b)
        assert np.allclose(q,y,rtol=0.,atol=1.e-12)and np.allclose(q,qi,rtol=0.,atol=1.e-12)
        assert np.allclose(w,r,rtol=0.,atol=1.e-12)and np.allclose(w,wi,rtol=0.,atol=1.e-12)
        anchor=np.max(np.min(abs(t[:,None]-q),axis=1))
        mean=max(np.max(abs((xx*pp).sum(1)-center))for xx,pp in ((q,w),(x,p),(z,s),(zi,si)))
        deviation=np.max(abs(((x-center)**2*p).sum(1)-v))
        v0=((q-center)**2*w).sum(1)
        v1=((z-center)**2*s).sum(1)
        v2=((zi-center)**2*si).sum(1)
        varmean=np.max(abs((x*p).sum(1)-center))
        u=beta_chart(x.ravel(),a,b)
        err=np.max(abs(u[2]-np.repeat(x,4,axis=0)))
        errp=np.max(abs(u[3]-np.repeat(p,4,axis=0)))
        def rank(q):
            z=.5*(1.+q)
            return betainc(a,b,z[:,1])-betainc(a,b,z[:,0])
        rankerr=np.max(abs(rank(z[:,:2])+rank(z[:,2:])-1.))
        if a==b==1.:
            h,k=four(t)
            assert np.max(abs(x-h))<1.e-10 and np.max(abs(p-k))<1.e-9
        # Independent posterior by direct densities with 3 latent models.
        scale=.57
        c=rng.uniform(.6,2.,(n,3))
        L=rng.uniform(0.,1.,(n,3));L/=L.sum(1,keepdims=True)
        shift=rng.normal(size=(n,1))
        e=np.stack([-.5*shift**2/c-.5*np.log(c),shift/c,1./c],axis=-1)
        approx=normalized(e,q,x,p,scale,center,L)
        direct=[]
        for signal in q.T:
            obs=shift+scale*signal[:,None]
            prob=np.exp(-.5*(obs[:,:,None]-scale*x[:,None,:])**2/c[:,:,None])
            prob=np.sum(prob*(L/np.sqrt(c))[:,:,None],axis=1)*p
            direct.append(np.sum((x-center)*prob,axis=1)/prob.sum(axis=1))
        posterior=np.max(abs(approx-np.column_stack(direct)))
        assert max(anchor,mean,deviation,posterior)<1.e-12
        assert max(err,errp,rankerr)<3.e-6,(a,b,err,errp,rankerr)
        rows.append(dict(a=a,b=b,n=n,seed=KEY+i,mu=center,v=v,anchor=anchor,mean=mean,
                         deviation=deviation,posterior=posterior,pmin=p.min(),
                         reanchor=err,prob=errp,rank=rankerr,mean4=varmean,
                         var2=np.var(v0),mirror=np.var(v1),iid=np.var(v2)))
        # Quadrature on X and standard normal noise separately. The test
        # quantities are nonlinear moments rather than chart polynomials.
        eps,weight=roots_hermitenorm(40)
        weight=weight/np.sqrt(2.*np.pi)
        for count in (64,256):
            tau,mass=quadrature(a,b,count)
            q,w,x,p=beta_chart(tau,a,b)
            h=lambda t:np.cos(6.1*t+.71)*np.exp(.8*t)
            actual=np.sum(mass*h(tau))
            alt=np.sum(mass[:,None]*h(q)*w)
            ref=np.sum(mass[:,None]*h(x)*p)
            # Gaussian observation Y = .37*t + e, integrate true residual
            # of the posterior control against J(y)=sin(y)+.25*y*y.
            def bias(nodes,weights):
                total=0.
                for z,prob in zip(eps,weight):
                    d=np.broadcast_to(np.array([[[-.5*z*z,z,1.]]]),(len(q),1,3))
                    terms=normalized(d,q,nodes,weights,.37,center)
                    y=.37*q+z
                    J=np.sin(y)+.25*y*y
                    total+=prob*np.sum(mass[:,None]*w*(terms-q+center)*J)
                return total
            corr=bias(x,p)
            # Flat masses do not preserve the mean, so use the elementary
            # posterior formula directly rather than its small-shift option.
            wrong=0.
            for z,prob in zip(eps,weight):
                for j in range(2):
                    y=.37*q[:,j]+z
                    J=np.sin(y)+.25*y*y
                    weights=np.exp(-.5*(y[:,None]-.37*x)**2)
                    pred=(weights*x).sum(1)/weights.sum(1)
                    wrong+=prob*np.sum(mass*w[:,j]*(pred-q[:,j])*J)
            vs=((q-center)**2*w).sum(1)
            vq,vw,vm,vp=mirror_chart(tau,a,b)
            va=((vm-center)**2*vp).sum(1)
            integ.append(dict(a=a,b=b,count=4*count,v=v,physical=alt-actual,posterior=ref-actual,
                              correct=corr,flat=wrong,var2=np.sum(mass*(vs-v)**2),
                              mirror=np.sum(mass*(va-v)**2),iid=.5*np.sum(mass*(vs-v)**2)))
        print(a,b,format(err,'.2g'),format(errp,'.2g'),format(rankerr,'.2g'),
              format(corr,'.3g'),format(wrong,'.3g'),flush=True)
    save('gramaudit_orbit_beta_check',rows)
    save('gramaudit_orbit_beta_quad',integ)


if __name__=='__main__':check()
