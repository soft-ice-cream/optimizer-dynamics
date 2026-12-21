"""Integrate the finite sensor law rather than treating its estimate as exact.

At vanishing lambda the raw physical observation is x plus sensor noise.
Its parameter tangent after centering has a finite nonzero continuation,
R(x) times the slope contrast. Difference-based sensor variance uses all
nonconstant DCT coefficients and is correlated with the slope, so the exact
sensor prior includes two weighted characteristic functions. Positive lambda
adds only the leading slow-process Gram at frozen initial x. This is a
deterministic comparator, not an exact finite-lambda physical Bayes rule.
"""
from common import np, save, time
from functools import lru_cache
from scipy.special import roots_legendre, roots_hermitenorm
from scipy.interpolate import CubicSpline
from gramaudit_moments import AMP, SIG_LO, SIG_HI, exact_contrasts
from gramaudit_bound import D1, V1
from gramaudit_bias import coefficient


@lru_cache(None)
def spectral(K):
    j=np.arange(1,K)
    w=np.pi*j/(2.*K)
    eigen=4.*np.sin(w)**2
    rates=eigen/(2.*(K-1.))
    slope=-2.*np.sqrt(2.)*np.cos(w)*(j%2)/(eigen*K*K)
    C=exact_contrasts(K)[0]
    assert abs(np.sum(slope**2)-C)<1.e-14
    assert abs(np.sum(rates)-1.)<1.e-14
    assert abs(rates@(slope**2)-.5/K**3)<1.e-14
    return rates,slope


@lru_cache(None)
def distributions(K,nfft=8192):
    # Transform standardized V. Its law is a weighted sum of exponentials.
    if K<12 or nfft%2:raise ValueError('Check Fourier tails separately outside K>=12')
    rate,slope=spectral(K)
    sd=np.linalg.norm(rate)
    x=np.arange(nfft)*64./nfft-32.
    t=np.fft.rfftfreq(nfft,d=64./nfft)*2.*np.pi/sd
    out=[]
    for low in range(0,len(t),128):
        k=t[low:low+128]
        a=1.-1j*k[:,None]*rate
        phi=np.exp(-1j*k-np.sum(np.log(a),axis=1))
        h=(1./a)@(slope*slope)
        q=(1./a)@(rate*slope*slope)
        out.append(phi[:,None]*np.stack([np.ones_like(h),h,q],axis=1))
    char=np.concatenate(out,0)
    pdf=np.fft.fftshift(np.fft.irfft(char.conj(),n=nfft,axis=0),axes=0)*(nfft/64.)
    # h and q are joint densities multiplied by E[sum a_k^2*E_k | V]
    # and E[sum rate_k*a_k^2*E_k | V], not conditional means themselves.
    return sd,CubicSpline(x,pdf,axis=0),x,pdf


def quadrature(a,b,order):
    x,w=roots_legendre(order)
    return .5*(a+b)+.5*(b-a)*x,.5*w


@lru_cache(None)
def sigma_grid(K,order):
    # Resolve both O(K^(-1/2)) boundary layers on the *standard deviation*
    # axis. A single fixed-order global rule eventually misses the lower one.
    sd=np.linalg.norm(spectral(K)[0])
    points=[SIG_LO,SIG_HI,.04,.07,.11]
    for t in (1.,3.,6.):
        if t*sd<1.:
            points.append(SIG_LO/np.sqrt(1.-t*sd))
        points.append(SIG_HI/np.sqrt(1.+t*sd))
    r=sorted({x for x in points if SIG_LO<=x<=SIG_HI})
    x,w=roots_legendre(max(8,order//4))
    a=np.array(r[:-1])[:,None]
    b=np.array(r[1:])[:,None]
    return (.5*((a+b)+(b-a)*x)).ravel(),(.5*(b-a)*w/(SIG_HI-SIG_LO)).ravel()


@lru_cache(None)
def sensor(K,order,nfft):
    sig,mass=sigma_grid(K,order)
    c=exact_contrasts(K)[0]
    sd,fn,grid,pdf=distributions(K,nfft)
    x,w=roots_legendre(max(18,order//2))
    lo=max(-18.,-1./sd)
    hi=29.
    data=[]
    for sigma in sig:
        s=sigma*sigma
        low=(SIG_LO**2/s-1.)/sd
        high=(SIG_HI**2/s-1.)/sd
        knots=sorted({lo,hi,*[z for z in (-6.,-3.,0.,3.,6.,10.,16.,low,high)if lo<z<hi]})
        a=np.array(knots[:-1])[:,None]
        b=np.array(knots[1:])[:,None]
        t=(.5*(a+b)+.5*(b-a)*x).ravel()
        weight=(.5*(b-a)*w).ravel()
        raw=s*(1.+sd*t)
        denom=np.clip(raw,SIG_LO**2,SIG_HI**2)
        z=np.tanh(.8*np.log(denom/.07**2))
        f,h,q=(fn(t)*weight[:,None]).T
        active=(raw==denom)
        derivative=s*q*active/(denom**2)
        values=np.stack([f,s*h/denom**2,f/denom,f/denom**2,
                         c*f/denom-derivative,.8*derivative*(1.-z*z)],axis=0)
        data.append(values@np.stack([np.ones_like(z),z,z*z],1))
    vals=np.stack(data,0)
    assert abs(vals[:,0,0]-1.).max()<2.e-8
    tags='one sensor inverse square drift derivative'.split()
    return sig,mass,{k:vals[:,i,:]for i,k in enumerate(tags)}


@lru_cache(None)
def action(order,gh,K):
    sigma,_=sigma_grid(K,order)
    p,t=quadrature(.45,1.85,max(order//2,24))
    x,w=roots_hermitenorm(gh)
    z=np.ravel(x[:,None]+1j*x[None,:])
    weight=np.ravel(t[:,None]*np.outer(w,w).ravel()[None,:])/(2.*np.pi)
    u=np.repeat(np.sqrt(p),len(z))
    eps=np.tile(z,len(p))/np.sqrt(K)
    values={}
    for i,s in enumerate(sigma):
        y=u+s*eps
        y/=np.maximum(1.,abs(y)/1.6)
        e=abs(y)**2
        g=np.tanh((e-1.15)/.4)
        basis=weight[:,None]*np.stack([np.ones_like(g),g,g*g],axis=1)
        for j in (0,1,2,3):
            for k,f in (('A',e**j),('B',(u*y)**j),('C',u*u*e**j),('D',u*y*e**j)):
                tag=k+str(j)
                if tag not in values:values[tag]=np.empty((len(sigma),3))
                values[tag][i]=f.real@basis
    return values


@lru_cache(None)
def prior(K,m,la,order=48,gh=10,nfft=8192):
    s,t,b=sensor(K,order,nfft)
    a=action(order,gh,K)
    M=np.zeros((5,5))
    B=np.zeros(5)
    i=np.arange(5)
    def count(j):
        q=(i==j).astype(int)
        return np.add.outer(q,q)
    feature=[(count(j+1),count(j+3))for j in range(2)]
    def factor(which,r,k):
        U,V=feature[which]
        return (a[r].T@(t[:,None]*b[k]))[U,V]
    def pair(q,k,r,l):
        return factor(0,q,k)*factor(1,r,l)
    A='A'+str(m)
    F='A'+str(m-1)
    c=2.**(-m-1)
    z=m*m
    H=exact_contrasts(K)[1]
    # At lambda=0, this is the exact sensor Gram before numerical integration.
    M+=c*(z*pair(F,'sensor','A1','one')+pair(A,'one','A0','sensor'))
    M+=c*la*H*D1*(z*pair(F,'square','A1','one')+pair(A,'one','A0','square'))
    M+=c*la*H*.5*z*V1*(
        pair('C'+str(m-1),'square','A1','one')+
        pair(A,'one','C0','square')+
        pair('D'+str(m-1),'inverse','D0','inverse'))
    r='B'+str(m-1)
    l='B'+str(m)
    B+=z*pair(r,'drift','B1','one')[:,0]+pair(l,'one','B0','drift')[:,0]
    B[3]+=z*pair(r,'derivative','B1','one')[0,0]
    B[4]+=pair(l,'one','B0','derivative')[0,0]
    B*=AMP*c/3.
    return M,B


def check():
    rows=[]
    start=time.perf_counter()
    for K in (12,48,192,512,768,3072):
        rate,slope=spectral(K)
        sd,fn,x,pdf=distributions(K)
        unit=np.array([1.,np.sum(slope*slope),.5/K**3])
        y=pdf/unit[None,:]
        mass=np.sum(y,axis=0)*64./len(y)
        second=np.sum(y[:,0]*x**2)*64./len(y)
        first=(x@y)*64./len(y)
        mean=np.array([0.,rate@(slope*slope)/(sd*unit[1]),np.sum((rate*slope)**2)/(sd*unit[2])])
        assert np.max(abs(first-mean))<1.e-8 and abs(second-1.)<1.e-8
        for m in (1,2,3):
            M,B=prior(K,m,0.)
            M1,B1=prior(K,m,0.,80,16,16384)
            v=np.linalg.solve(M,B)
            u=np.linalg.solve(M1,B1)
            deviation=K*(M[0,0]*AMP/3.-B[0])
            diff=lambda p,q:np.linalg.norm(p-q)/np.linalg.norm(q)
            row=dict(K=K,m=m,mass=max(abs(mass-1.)),first=max(abs(first-mean)),
                     second=abs(second-1.),minimum=y.min(),M=diff(M,M1),
                     B=diff(B,B1),v=diff(v,u),offset=deviation,
                     target=coefficient(m)[1],ratio=deviation/coefficient(m)[1])
            assert max(row[k]for k in ('M','B','v'))<2.e-5,row
            rows.append(row)
        print(K,round(time.perf_counter()-start,2),rows[-1]['ratio'],rows[-1]['v'],flush=True)
        save('gramaudit_sensor_prior_check',rows)


if __name__=='__main__':check()
