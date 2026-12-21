"""Prior-predictive posterior TV envelope for the trained tanh network.

Signed intervals, dyadic cells and a third-order Taylor expansion with
explicit fourth derivative enclosure. No libm transcendental functions
inside the computed bound. The theorem is for the exact-math emulator whose
parameters are the stored binary64 numbers. See markov_envelope for the
floating-point assumptions.
"""
from markov_envelope import *
from markov_study import weights,CASES,LENGTHS
from math import comb,factorial
from functools import lru_cache
def down(x):return np.nextafter(x,-np.inf)
class Iv:
    __array_priority__=100
    def __init__(self,l,h=None):
        if h is None and isinstance(l,Fraction):
            self.l=down(float(l));self.h=up(float(l))
        else:
            self.l=np.asarray(l,dtype=float);self.h=self.l if h is None else np.asarray(h,dtype=float)
    def __add__(self,o):
        a=iv(o)
        return Iv(down(self.l+a.l),up(self.h+a.h))
    __radd__=__add__
    def __neg__(self):return Iv(-self.h,-self.l)
    def __sub__(self,o):return self+(-iv(o))
    def __rsub__(self,o):return (-self)+o
    def __mul__(self,o):
        a=iv(o)
        x=self.l*a.l;y=self.l*a.h;z=self.h*a.l;t=self.h*a.h
        return Iv(down(np.minimum(np.minimum(x,y),np.minimum(z,t))),
                  up(np.maximum(np.maximum(x,y),np.maximum(z,t))))
    __rmul__=__mul__
    def __truediv__(self,o):
        a=iv(o)
        if np.min(a.l)<=0.:raise ValueError('positive denominator needed')
        return self*Iv(down(1./a.h),up(1./a.l))
    def norm(self):return np.maximum(abs(self.l),abs(self.h))
    def __getitem__(self,i):return Iv(self.l[i],self.h[i])

def iv(o):return o if isinstance(o,Iv)else Iv(o)
def logseries(x):
    # x in [1,2]. 2 atanh((x-1)/(x+1)), omitted terms between 0 and 2e-19.
    y=(x-1.)/(x+1.);z=y*y
    s=iv(0.)
    for j in range(17,-1,-1):s=s*z+Fraction(1,2*j+1)
    return (2.*y)*s+Iv(0.,up(2.e-19))
def tangent(t):
    if np.max(t.norm())>32.:raise ValueError('exponent range')
    #  exp(-2t/64), Taylor on [-1,1], then six squarings.
    x=t*(-1./32.)
    s=iv(1.)
    for j in range(24,0,-1):s=1.+(s*x)/j
    err=iv(Fraction(3,factorial(25))).h
    s=s+Iv(-err,err)
    for j in range(6):s=s*s
    return (1.-s)/(1.+s)
@lru_cache(8)
def regions(n):
    if n not in (128,256,512,1024,2048,4096,8192):raise ValueError('dyadic partitions')
    j=np.repeat(np.arange(7),n)
    base=8.*(1<<j)
    h=base/n
    left=base-8.+(np.arange(7*n)%n)*h
    c=left+.5*h
    rad=div(.5*h,8.+c)
    s=logseries(iv((c+8.)/base))+j*logseries(iv(2.))
    return left,c,s,rad
def exact_poly(c,rad,idx):
    # w=c+(8+c)x. Calculate exact-polynomial Taylor coefficients and
    # enclose the neglected powers at |x|<=rad by absolute summation.
    z=iv(c);r=iv(c+8.)
    out=[iv(0.) for _ in range(4)]
    rem=0.
    h=Fraction(1,200)
    for k in range((S-idx)//2,-1,-1):
        j=2*k+idx
        a=(-1)**(j//2)*comb(S,j)*h**j
        rem=add(mul(add(c,mul(8.+c,rad)),rem),mul(mul(8.+c,power(rad,4)),out[3].norm()))
        for p in range(3,0,-1):out[p]=z*out[p]+r*out[p-1]
        out[0]=z*out[0]+a
    return out,rem
@lru_cache(8)
def true_polys(n):
    left,c,s,rad=regions(n)
    return [exact_poly(c,rad,i) for i in (2,1)]
def intervals(b,n=2048):
    if b['mode']!='mlp' or np.max(abs(b['h']))>5. or not b['scale']>0:raise ValueError
    left,c,s,rad=regions(n)
    a,h=b['h'].reshape(2,-1)
    t=tangent(s[:,None]*a+h)
    slope=iv(a)*(1.-t*t)
    z=1.+2.*a*t
    q=z*(z+1.)-2.*iv(a)*a*(1.-t*t)
    v=[t,slope,-z*slope/2.,slope*q/6.]
    # d4/dx4 <= |a|*((3+2A)*((1+2A)*(2+2A)+2A^2)+A*(6A+12A^2))/(1-rad)^4
    A=iv(abs(a))
    J=(3.+2.*A)*((1.+2.*A)*(2.+2.*A)+2.*A*A)+A*(6.*A+12.*A*A)
    denom=1.-iv(rad)
    rem=((A*J/24.)/((denom*denom)*(denom*denom))[:,None]).h
    rr=power(rad,4)
    ans=[]
    for l,scale in enumerate((Fraction(1,200),Fraction(1,10))):
        y,R=true_polys(n)[l]
        w=b['coef'].reshape(2,-1)[l]
        poly=[iv(w[0]),iv(0.),iv(0.),iv(0.)]
        for j,o in enumerate(w[1:]):
            for k in range(4):poly[k]=poly[k]+v[k][:,j]*o
            R=add(R,mul(rr,mul(rem[:,j],(iv(abs(o))*scale).h)))
        base=0.
        for k in range(3,-1,-1):
            err=(poly[k]*scale-y[k]).norm()
            base=add(mul(base,rad),err)
        ans.append(add(R,base))
    val=np.stack(ans)
    if not np.isfinite(val).all():raise ArithmeticError('Not finite')
    return val
@lru_cache(16)
def queries(n,cells):
    left,c,s,rad=regions(n)
    lo=8.*np.arange(cells)/cells
    i,j=np.triu_indices(cells)
    l=(lo[i]*lo[j])**2
    u=geometry(cells,1)[3]
    a=np.searchsorted(left,l,side='right')-1
    b=np.searchsorted(left,u,side='right')-1
    assert min(a)>=0 and max(b)<len(left) and min(b-a)>=0
    return a,b
def collect(vals,n,cells):
    a,b=queries(n,cells)
    v=vals.copy()
    maximum=np.zeros((len(vals),len(a)))
    step=1
    while step<=np.max(b-a+1):
        idx=np.flatnonzero((b-a+1>=step)&(b-a+1<2*step))
        maximum[:,idx]=np.maximum(v[:,a[idx]],v[:,b[idx]+1-step])
        v=np.maximum(v[:,step:],v[:,:-step])
        step*=2
    return maximum
def check():
    from markov_neural import predict
    from markov_bound import integrate
    from markov_neural import features
    rng=np.random.default_rng(3519020100)
    rows=[]
    for n,r in ((1024,14),(10000,0)):
        b=weights(n,r)
        for k in ('N','O','NF'):
            u=b[k]
            for size in (256,1024,2048):
                a=intervals(u,size)
                left,c,s,rad=regions(size)
                p=left+(c-left)*2.*rng.uniform(size=len(c))
                coef=features(np.log1p(p/8.),u['h'])@u['coef'].reshape(2,-1).T
                true=[]
                for idx in (2,1):
                    co=[(-1)**(j//2)*comb(20,j)*.005**j for j in range(idx,21,2)]
                    true.append(np.polynomial.polynomial.polyval(p,co))
                ratio=abs(coef.T*np.array([.005,.1])[:,None]-true)/a
                assert ratio.max()<1.
                aa,bb=collect(a,size,128)
                ii,jj=queries(size,128)
                for l in rng.integers(len(ii),size=500):
                    assert aa[l]==a[0,ii[l]:jj[l]+1].max()and bb[l]==a[1,ii[l]:jj[l]+1].max()
                t=finish(u,100,aa,bb,128)
                est=integrate(u,100,192,model=predict)['pv']
                assert t>=est
                row=dict(n=n,r=r,method=k,parts=size,bound=t,prior=est,ratio=ratio.max())
                print(row,flush=True);rows.append(row)
    save('markov_nn_bound_check',rows)
def run(k='N',n=2048,cells=256):
    out=[];start=time.perf_counter()
    for count,r in CASES:
        b=weights(count,r)[k]
        vals=intervals(b,n)
        aa,bb=collect(vals,n,cells)
        for T in LENGTHS:
            bound=finish(b,T,aa,bb,cells)
            out.append(dict(n=count,r=r,key=k,T=T,cells=cells,parts=n,envelope=bound))
        if r%4==0:print(k,count,r,bound,round(time.perf_counter()-start,3),flush=True)
    save('markov_nn_bound_'+k,out)
if __name__=='__main__':
    if sys.argv[1:]:run(*sys.argv[1:])
    else:check()
