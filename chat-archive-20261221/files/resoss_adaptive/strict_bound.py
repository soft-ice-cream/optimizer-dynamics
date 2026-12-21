"""Rational certificate for the five-statistic gap. Standard library only.
No posterior quadrature, simulation, input tables or floating point inequalities.
"""
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import json

def bounds(x):
    if isinstance(x,tuple):return x
    return (Q(x),Q(x))
def plus(*xs):
    return tuple(sum(r) for r in zip(*(bounds(x) for x in xs)))
def times(*xs):
    a=b=Q(1)
    for x in xs:
        p,q=bounds(x)
        v=(a*p,a*q,b*p,b*q)
        a,b=min(v),max(v)
    return a,b
def neg(x):return times(-1,x)
def inv(x):
    a,b=bounds(x)
    assert 0<a<=b
    return 1/b,1/a
def sqrt(x):
    a,b=bounds(x)
    n=10**12
    lo=Q(isqrt(int(a*n*n)),n)
    hi=Q(isqrt(int(b*n*n))+1,n)
    assert 0<=lo and lo*lo<=a<=b<=hi*hi
    return lo,hi
def geometry():
    # Angles are j*pi/8 for the 192 samples, j=0,...,191.
    root=sqrt(2)
    b=times(Q(1,2),root)
    c=times(Q(1,2),sqrt(plus(2,root)))
    a=times(Q(1,2),sqrt(plus(2,neg(root))))
    z=[0,a,b,c,1,c,b,a]
    sin=z+[neg(x) for x in z]
    cot=times(plus(1,c),inv(a))
    F=[0]*4
    aa=(Q(0),Q(0))
    for j in range(192):
        p,q=sin[(j+4)%16],sin[j%16]
        u=times(Q(-2*j,64),q)
        v=times(Q(1,64),plus(times(2*j,p),neg(times(cot,q))))
        aa=plus(aa,times(u,u),times(v,v))
        F=[plus(x,times(y,z)) for x,y,z in zip(F,(u,u,v,v),(p,q,p,q))]
    norm=plus(*(times(x,x) for x in F))
    tr2=plus(times(F[0],F[0]),times(F[3],F[3]),times(2,F[1],F[2]))
    W=plus(aa,times(Q(-1,96),norm))
    assert 575<W[0]<=W[1]<576
    assert norm[1]<165000 and tr2[1]<0
    return W,norm,tr2

def certificate(r=7):
    if r not in (7,9,12):raise ValueError('Check ranks 7, 9 or 12')
    M,k=96,190
    mu=Q(23,20)
    lo=Q(18,1000);hi=Q(16,100)
    l=1/(16*hi**2);u=1/(16*lo**2)
    def moment(p):
        return Q(16)**(-p)*(hi**(1-2*p)-lo**(1-2*p))/((1-2*p)*(hi-lo))
    rho=moment(-1)
    tau=moment(1)
    assert tau==1/(16*lo*hi)
    # g(t)=(t-l)(1-t/u), h(t)=g'(t)+2g(t)/t.
    g=[-l,1+l/u,-1/u]
    def coeff(i):return i+Q(r-3,2)
    num=sum(v*moment(i) for i,v in enumerate(g))
    den=sum(v*w*moment(i+j-1)*(coeff(i)*coeff(j)/(r-2)-coeff(i)+Q(r,4))
            for i,v in enumerate(g) for j,w in enumerate(g))
    loss=num**2/(r*den)
    assert den>0 and loss>{7:Q(399,100),9:Q(332,100),12:Q(262,100)}[r]
    W,norm,tr2=geometry()
    # sqrt(3*v/2) < gap/2 for every conditional observation variance v.
    gap=plus(sqrt(Q(37,10)),neg(sqrt(Q(9,10))))
    assert 4*Q(3,2)*16*hi**2/M<gap[0]**2
    # d=2 isotropic annulus. Use Cauchy-Schwarz on E[sqrt(tau)].
    ramp=2*sqrt(Q(2,3)*M*tau)[1]/gap[0]
    carrier=2*mu*norm[1]/M**2*ramp
    linear_upper=2*mu*W[1]*(tau-loss)+carrier
    proxy_lower=2*mu**2*W[0]*(k-2)*tau/(k*(mu+rho/M))
    assert proxy_lower>Q(2839128,100)
    assert linear_upper<{7:Q(2657675,100),9:27468,12:28388}[r]
    assert proxy_lower-linear_upper>{7:1814,9:923,12:3}[r]
    return dict(tr_W=W,carrier_frob_sq=norm,carrier_trace_square=tr2,
                E_rho=rho,E_tau=tau,weighted_loss_lower=loss,annulus_fisher_upper=ramp,
                annulus_score_upper=carrier,linear_information_upper=linear_upper,
                proxy_information_lower=proxy_lower,difference_lower=proxy_lower-linear_upper)
def serialize(d):
    def conv(x):
        if isinstance(x,tuple):return [conv(t) for t in x]
        return dict(exact=str(x),approx=float(x))
    return {k:conv(v) for k,v in d.items()}
if __name__=="__main__":
    payload=serialize(certificate())
    dest=Path(__file__).resolve().parent/"results"
    dest.mkdir(exist_ok=True)
    more={str(r):serialize(certificate(r)) for r in (9,12)}
    (dest/"strict_bound.json").write_text(json.dumps(dict(payload,adaptive=more),indent=2)+"\n",encoding="utf8")
    for k,v in payload.items():print(k,[x["approx"] for x in v] if isinstance(v,list) else v["approx"])
