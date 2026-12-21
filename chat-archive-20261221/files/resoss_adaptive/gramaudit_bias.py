"""Sensor-only first bias coefficient and an independent boundary check.

The coefficient describes the intercept normal equation as lambda tends to
zero; lambda=0 itself is not a training task, since b vanishes there.
"""
from common import np, save
from scipy.integrate import quad
from gramaudit_moments import SIG_LO, SIG_HI, AMP, terms

SEED=3188550000


def moment(a,b,p):
    return ((b**(p+1)-a**(p+1))/((p+1)*(b-a))if p!=-1 else np.log(b/a)/(b-a))


def coefficient(m):
    prior=lambda k:moment(.45,1.85,k)
    s2=moment(SIG_LO,SIG_HI,2)
    inv=1./(SIG_LO*SIG_HI)
    g=2.**(-m-1)
    h=g*(m*m*prior(m-1)*prior(1)+prior(m))*inv
    own=0. if m==1 else m*m*(m-1)**2*prior(m-2)*prior(1)
    mix=2.*m*m*prior(m-1)*s2*inv
    relative=45./16.+2.*g*(own+mix)/h
    assert abs(h/terms(m)[0][0,0]-1.)<1.e-10
    return relative,AMP*h*relative/36.,h


def sigma_integral(v):
    # E_sigma [(sigma^2-a)/a^2], a=clip(sigma^2*v); evaluate near an
    # endpoint with factored polynomials to avoid catastrophic cancellation.
    x,y=SIG_LO,SIG_HI
    low=np.clip(x/np.sqrt(v),x,y)
    high=np.clip(y/np.sqrt(v),x,y)
    l=(low-x)**2*(low+2.*x)/(3.*x**4)
    m=(1.-v)*(1./low-1./high)/v**2
    r=-(y-high)**2*(high+2.*y)/(3.*y**4)
    return (l+m+r)/(y-x)


def check():
    rows=[]
    x,y=SIG_LO,SIG_HI
    for v in (.001,.1,.5,.99,.99999,1.,1.00001,1.01,2.,10.,100.):
        lo=np.clip(x/np.sqrt(v),x,y)
        hi=np.clip(y/np.sqrt(v),x,y)
        def f(r):
            a=min(max(r*r*v,x*x),y*y)
            return (r*r-a)/a**2
        z=quad(f,x,y,points=[lo,hi],epsrel=1.e-11,epsabs=1.e-11)[0]/(y-x)
        a=sigma_integral(v)
        err=abs(a-z)/(1.+abs(z))
        assert err<1.e-10,(v,z,a)
        rows.append(dict(v=v,analytic=a,quad=z,err=err))
    save('gramaudit_bias_check',rows)
    out=[]
    for m in (1,2,3):
        k,s,h=coefficient(m)
        out.append(dict(m=m,relative=k,offset=s,h=h))
    save('gramaudit_bias_coefficients',out)
    print(out,flush=True)


def spread(K,n,key):
    rng=np.random.default_rng(key)
    C=(1.-1./K**2)/12.
    j=(np.arange(K)-.5*(K-1))/K**1.5
    scale=4.*(K-1)*(1.-1./(2.*C*K**3))
    size=min(1024,300000//K)
    samples=[]
    for i in range(0,n,size):
        y=rng.standard_normal((min(size,n-i),K,2))
        a=np.einsum('nki,k->ni',y,j)
        t=np.diff(y,axis=1)-a[:,None,:]/(C*K**1.5)
        samples.append(np.sum(t*t,axis=(1,2))/scale)
    v=np.concatenate(samples)
    z=(v-1.)*np.sqrt(K)
    delta=K*(sigma_integral(v)*SIG_LO*SIG_HI+(v-1.))
    se=lambda x:x.std(ddof=1)/np.sqrt(n)
    # trace [(P D'D P)^2] = tr[(D'D)^2]-2*a'(D'D)^2*a/C+(a'D'D*a/C)^2
    trace=6.*K-8.-4./(C*K**3)+((K-1)/(C*K**3))**2
    var=4.*K*trace/scale**2
    adjust=delta-1.875*(z*z-var)
    return dict(K=K,key=key,n=n,mean=z.mean(),mean_se=se(z),var=np.mean(z*z),var_ref=var,
                low=np.mean(np.minimum(z,0.)**2),high=np.mean(np.maximum(z,0.)**2),
                estimate=delta.mean(),se=se(delta),adjusted=adjust.mean(),adjusted_se=se(adjust),
                target=45./16.)


def main():
    check()
    rows=[]
    for K in (12,48,192,768,1536,3072):
        row=spread(K,65536,SEED+K)
        print(K,row['estimate'],row['adjusted'],row['adjusted_se'],flush=True)
        rows.append(row)
    save('gramaudit_bias',rows)


if __name__=='__main__':main()
