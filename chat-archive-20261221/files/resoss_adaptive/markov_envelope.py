"""Outward-rounded variant of the analytic cell bound (not posterior quadrature).

Assumptions: IEEE-754 binary64 elementary +,* and / with round-to-nearest;
no fast math. Our square grid is dyadic. No library sin/log/exp evaluations
or numerical posterior integrations enter the bound. All arrays here are
nonnegative upper bounds, except the explicit lower variance parameter.
"""
from common import *
from markov_bound import differences
from fractions import Fraction
from functools import lru_cache
from markov_periodic import S
def up(x):return np.nextafter(x,np.inf)
def add(a,b):return up(np.add(a,b))
def mul(a,b):return up(np.multiply(a,b))
def div(a,b):return up(np.divide(a,b))
def power(x,n):
    z=1.
    while n:
        if n%2:z=mul(z,x)
        n//=2
        if n:x=mul(x,x)
    return z
def root(x):
    # An upper bound from AM-GM for any positive trial root, avoiding the
    # need to assume a correctly-rounded square root.
    y=np.maximum(np.sqrt(x),1.e-150)
    return mul(.5,add(y,div(x,y)))
def poly(a,x):
    z=0.
    for c in a[::-1]:z=add(up(c),mul(z,x))
    return z
def negexp(x):
    # x is exact dyadic; exp(-x) <= (1+x/65536)^(-65536)
    base=1.+x/65536.
    if np.max(abs((base-1.)*65536.-x))>0.:raise ValueError('Non-dyadic input')
    return power(div(1.,base),65536)
def total(x):
    a=x.ravel()
    n=1<<(int(len(a))-1).bit_length()
    a=np.pad(a,(0,n-len(a)))
    while len(a)>1:a=add(a[::2],a[1::2])
    return a[0]
@lru_cache(8)
def geometry(cells,T):
    if cells not in (32,64,128,256,512)or not 1<=T<=100:raise ValueError
    h=8./cells
    lo=h*np.arange(cells);hi=lo+h
    i,j=np.triu_indices(cells)
    # 2/pi < .637. Integrate over the first quadrant only.
    mass=mul(mul(mul(up(.637),h*h),1.+(i!=j)),negexp(.5*(lo[i]**2+lo[j]**2)))
    M=hi[j]**2
    omega=hi[i]*hi[j]
    w=omega*omega
    rho=power(add(1.,div(w,40000.)),10)
    cond=div(hi[j],np.where(i==0,1.,lo[i]))
    cond[i==0]=np.inf
    r=np.minimum(cond,add(1.,div(M,10.)))
    N=mul(rho,r)
    traj=np.minimum(cond,add(1.,div(mul(T,M),10.)))
    # Q_true beta = 1/1000 in exact arithmetic. Initial norm squared is 1/2.
    v=add(.5,div(mul(T-1,power(N,2)),1000.))
    energy=mul(mul(mul(T,power(rho,2*(T-1))),power(traj,2)),v)
    return mass,M,omega,w,N,r,energy
def estimate(model,T,cells=128):
    if not np.isfinite(model['scale']) or not model['scale']>0.:
        raise ValueError('Use a positive fitted scale')
    a,b=differences(model)
    mass,M,omega,w,N,r,energy=geometry(cells,T)
    aa=poly(a,w);bb=poly(b,w)
    return finish(model,T,aa,bb,cells)
def finish(model,T,aa,bb,cells):
    mass,M,omega,w,N,r,energy=geometry(cells,T)
    gamma=Fraction(float(model['scale']))**2
    beta=Fraction(1,1000)
    inv=up(float(1/min(beta,gamma)))
    delta=up(float(abs(beta-gamma)))
    norm=up(float(gamma))
    eps=root(add(mul(w,power(aa,2)),power(bb,2)))
    gap=mul(omega,eps)
    eligible=(omega<=30.)&(bb<.0045)&(gap<.5)
    dm=mul(M,eps)
    ds=mul(dm,add(1.,mul(2.,gap)))
    rad=mul(ds,r)
    hi_inv=np.where(rad<.5,np.minimum(float(S),power(mul(r,add(1.,mul(2.,rad))),2)),float(S))
    lowinv=mul(inv,hi_inv)
    dq=add(mul(delta,power(N,2)),mul(mul(norm,ds),add(mul(2.,N),ds)))
    # Twice the conditional Pinsker bound, capped at twice TV <= 2.
    cost=root(add(mul(T,power(mul(dq,lowinv),2)),mul(mul(energy,power(dm,2)),lowinv)))
    term=np.where(eligible,np.minimum(2.,cost),2.)
    # 2 * P(max |theta| > 8) <= 4 sqrt(2/pi) exp(-32)/8 < 6e-15.
    ans=add(total(mul(mass,term)),up(6.e-15))
    return min(1.,float(ans))
def check():
    import markov_bound as mq
    from markov_response import fit,training
    t,x,y,z=training(3500086900,1024)
    rows=[]
    for hidden in (True,False):
        for degree in range(5):
            b=fit(t,x,y,z if hidden else None,order=degree)
            for T in (1,10,100):
                for cells in (64,128,256):
                    v=estimate(b,T,cells)
                    u=mq.cell_bound(b,T,cells)['bound']
                    rows.append(dict(hidden=int(hidden),degree=degree,T=T,cells=cells,plain=u,envelope=v))
                    assert v>=u
                print(hidden,degree,T,u,v,flush=True)
    save('markov_envelope_check',rows)
if __name__=='__main__':check()
