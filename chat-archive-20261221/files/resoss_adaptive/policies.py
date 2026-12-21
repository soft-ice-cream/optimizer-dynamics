"""Budget-dependent choices, never read verification data here."""
from pilots import *
from allocation import Plan, Moments, optimal, low, high, threshold, combine, risk
from functools import lru_cache
@lru_cache(None)
def frozen(tag,sector=0):
    d=next(r for r in table('scan') if r['case']==tag and int(r['group'])==sector)
    return Moments(*(float(d[k]) for k in ('h','l','k','norm2')))
@lru_cache(None)
def tariff():
    return price(),price('avg',True),price('avg',True,3),price('step')
def targeted(ell,v,S,C,a,d,D=None):
    """One targeted independently sampled stratum, all other bias ignored only at design.
    Minimize l/n + lambda^2*p^2*v/m + const - 2lambda D + lambda^2 S.
    The objective recorded here uses const=S when D is missing.
    """
    S=max(0.,S)
    if D is None:D=S
    cheap=Plan(int(C/a+1.e-8),0,0.,0.,0.)
    cheap=Plan(cheap.n,0,0.,0.,S+ell/cheap.n)
    M=int((C-a)/d+1.e-8)
    if M<=0 or D<=0:return cheap
    m=np.arange(1,M+1,dtype='d')
    n=np.floor((C-d*m)/a+1.e-8)
    assert n.min()>=1
    V=S+P*P*v/m
    lam=np.clip(np.divide(D,V,out=np.ones_like(V),where=V>0),0.,1.)
    score=ell/n+S-2*lam*D+lam*lam*V
    j=int(score.argmin())
    if score[j]+1.e-16>=cheap.predicted:return cheap
    return Plan(int(n[j]),int(m[j]),float(lam[j]),0.,float(score[j]))
def spec(kind,p,cost,price_main,price_pair,sector=0,pilot=0.,rep=-1,K=0):
    used=p.n*price_main+p.m*price_pair+pilot
    assert used<=cost+1e-10,(kind,used,cost)
    return dict(policy=kind,n=p.n,m=p.m,lam=p.lam,beta=p.beta,sector=sector,rep=rep,batches=K,charge=pilot,used=used)
def policies(tag,N,names,pl,actual=False):
    """The auxiliary 'actual' mode charges per-pilot elapsed instead of calibration costs."""
    C=budget(N);a,d,ds,c=tariff()
    x=frozen(tag);q=frozen(tag,3)
    for mode in names:
        v=price(mode)
        yield spec(mode,low(x,C,v),C,v,0)
    yield spec('step',high(x,C,c),C,0.,c)
    yield spec('frozen_full',optimal(x,C,a,d,True),C,a,d)
    yield spec('frozen',optimal(x,C,a,d),C,a,d)
    yield spec('frozen_focus',targeted(x.l,q.h+q.l-2*q.k,P**2*q.B,C,a,ds),C,a,ds,3)
    for sector in [0,3]:
        K=npilot(N,sector)
        label='paid_focus' if sector else 'paid'
        if K==0:
            yield spec(label,low(x,C,a),C,a,ds if sector else d,sector)
            continue
        pilots=[r for r in pl if r['case']==tag and int(r['sector'])==sector and int(r['batches'])==K]
        assert len(pilots)==R
        for i,r in enumerate(pilots):
            cost=float(r['seconds'] if actual else r['model_cost'])
            assert .0<cost<C
            xb=Moments(*(float(r[k]) for k in ('h','l','k','B')))
            if sector:
                p=targeted(float(r['ell']),float(r['v']),P**2*xb.B,C-cost,a,ds)
                yield spec(label,p,C,a,ds,3,cost,i,K)
            else:
                for kind,unbiased in [(label,False),('paid_full',True)]:
                    p=optimal(xb,C-cost,a,d,unbiased)
                    yield spec(kind,p,C,a,d,0,cost,i,K)
def plans(names,actual=False):
    rows=[];p=table('pilots')
    for tag in CASES:
        for N in GRID_N:
            C=budget(N)
            rows.extend([dict(case=tag,size=N,budget=C,**r) for r in policies(tag,N,names,p,actual=actual)])
    save('elapsed_plans' if actual else 'plans',rows)
    return rows
def check_target():
    rng=np.random.default_rng(723)
    e=0.;trials=0
    for j in range(50):
        l,v,S=rng.uniform(.1,1.,3)
        a,d,C=rng.uniform(.2,.9),rng.uniform(1.5,3.),rng.uniform(6.,25.)
        p=targeted(l,v,S,C,a,d)
        best=S+l/int(C/a)
        for m in range(1,1+int(C/d)):
            for n in range(1,1+int((C-m*d)/a)):
                r=S/(S+P**2*v/m)
                best=min(best,l/n+(1-r)**2*S+r*r*P*P*v/m)
                trials+=1
        e=max(e,abs(p.predicted-best));assert p.n*a+p.m*d<=C+1.e-10
    assert e<2e-12
    record('focused_check',dict(random_cases=50,integer_designs=trials,max_abs_error=e))
    print(trials,e)
if __name__=='__main__':check_target()
