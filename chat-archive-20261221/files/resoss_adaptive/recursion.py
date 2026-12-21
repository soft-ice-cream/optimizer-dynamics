"""Exact finite enumeration for error propagation, and a transparent scalar counterexample."""
from policies import *
from itertools import product
def verify():
    rng=np.random.default_rng(21014024)
    errors=[];approx=[]
    for j in range(12):
        d=5;S=9
        M=rng.normal(size=(4,d))
        lin=rng.normal(size=(S,d,2))*.3
        K=lin@lin.transpose(0,2,1)
        bias=rng.normal(size=(S,d))*.1
        # scalar independent signs, no simulation error after enumeration
        noise=rng.normal(size=(S,d))*.2
        eta=rng.uniform(.04,.5,S)
        lam=rng.uniform(0,1,S)
        choices=np.array(list(product([-1,1],repeat=S)))
        x=np.zeros((len(choices),d))
        for i in range(S):
            x=x+eta[i]*((1-lam[i])*bias[i]-choices[:,[i]]*noise[i]-x@K[i])
        reference=inner(x@M.T,x@M.T).mean()
        a=M.copy();v=0.;b=np.zeros(len(a))
        for i in reversed(range(S)):
            f=eta[i]*a
            b+=f@bias[i]*(1-lam[i])
            v+=np.sum((f@noise[i])**2)
            a=a@(np.eye(d)-eta[i]*K[i])
        errors.append(abs(reference-v-b@b))
    for T in (1,7,320,2000):
        for r in (.2,.95,.9995):
            w=r**np.arange(T)
            approx.append(abs(w.sum()**2/(w@w)-(1+r)/(1-r)*(1-r**T)/(1+r**T)))
    assert max(errors)<1.e-11 and max(approx)<1.e-9
    record('recursion_check',dict(cases=len(errors),trajectories_each=len(choices),max_error=max(errors),effective_error=max(approx)))
    print(max(errors),max(approx))
def examples():
    rows=[]
    a,d,ds,c=tariff();T=320
    for tag in CASES:
        x=frozen(tag)
        for typ in ('aligned','alternating'):
            for r in [0,.9,.97,.99,.995,.999,1.]:
                w=float(r)**np.arange(T)
                w/=w.sum()
                eff=1/(w@w)
                sign=np.ones(len(w)) if typ=='aligned' else (-1.)**np.arange(T)
                bias=max(0.,x.B)*(w@sign)**2
                xx=Moments(x.h/eff,x.l/eff,x.k/eff,bias)
                p=optimal(xx,512*a,a,d)
                end=optimal(xx,512*a,a,d,True)
                v=low(xx,512*a,a)
                rows.append(dict(case=tag,type=typ,factor=r,effective_steps=eff,per_step=512*a,
                      cost=eff*512*a,n=p.n,m=p.m,lam=p.lam,low=v.predicted,unbiased=end.predicted,
                      opt=p.predicted,rel=p.predicted/v.predicted))
    save('effective',rows)
if __name__=='__main__':verify();examples()
