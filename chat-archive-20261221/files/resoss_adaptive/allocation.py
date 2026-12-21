"""Joint allocation for a biased convex combination of two-level and cheap gradients."""
from common import *
from dataclasses import dataclass,asdict
@dataclass(frozen=True)
class Moments:
    h:float
    l:float
    k:float
    B:float
    def __post_init__(self):
        assert min(self.h,self.l)>0 and self.k**2<=self.h*self.l+1.e-11
    def varhi(self,p,N,beta):
        return self.h/p+(beta*beta*self.l-2*beta*self.k)*(1./p-1./N)
@dataclass(frozen=True)
class Plan:
    n:int
    m:int
    lam:float
    beta:float
    predicted:float
    @property
    def N(self):return self.n+self.m
def estimate(H,L,batch):
    # Each row is the mean gradient of one independent pilot batch.
    D=H-L
    H=H-H.mean(0);L=L-L.mean(0)
    scale=batch/(len(H)-1.)
    h,l,k=[float(inner(a,b).sum()*scale) for a,b in [(H,H),(L,L),(H,L)]]
    b=float(u2(D))
    return Moments(h,l,k,b)
def threshold(x,a,d):
    if a<=0 or d<=a or x.k<=0 or x.k*x.k*d<=a*x.h*x.l:return np.nan,np.nan
    f=np.sqrt(a*x.l);b=f*(x.k/x.l-1)+np.sqrt((d-a)*max(0.,x.h-x.k*x.k/x.l))
    if b<=0:return 0.,b
    return (f*b/x.B if x.B>0 else np.inf),b
def low(x,C,a):
    n=int(np.floor(C/a+1.e-8))
    if n<1:raise ValueError('Budget below one trajectory')
    return Plan(n,0,0.,0.,float(x.B+x.l/n))
def high(x,C,c):
    n=int(np.floor(C/c+1.e-8))
    if n<1:raise ValueError('Budget below one trajectory')
    return Plan(0,n,1.,0.,float(x.h/n))
def optimal(x,C,a,d,unbiased=False):
    """Exact integer optimum in the two-level class, for supplied moments. Keep m=0 if feasible."""
    B=max(x.B,0.)
    M=int(np.floor(C/d+1.e-8))
    if M==0:
        if unbiased:raise ValueError('No pair possible')
        return low(x,C,a)
    m=np.arange(1,M+1,dtype='d')
    n=np.floor((C-d*m)/a+1.e-8)
    assert n.min()>=0
    N=n+m
    u=x.l/N;w=x.k/N
    beta=x.k/x.l
    v=x.varhi(m,N,beta)
    if unbiased:
        r=np.ones_like(m)
    else:
        den=np.maximum(0.,v+u-2*w)+B
        r=np.clip(np.divide(u-w+B,den,out=np.zeros_like(u),where=den>0),0.,1.)
    score=(1-r)**2*(u+B)+2*r*(1-r)*w+r*r*v
    j=int(score.argmin())
    if not unbiased and (a<=C+1.e-14):
        b=low(Moments(x.h,x.l,x.k,B),C,a)
        if b.predicted<=score[j]+1.e-16:return b
    return Plan(int(n[j]),int(m[j]),float(r[j]),beta,float(score[j]))
def risk(x,plan):
    """Evaluate the plan on independent moments, including if beta is misspecified."""
    if plan.m==0:return x.l/plan.n+x.B
    u=x.l/plan.N;w=x.k/plan.N
    v=x.varhi(plan.m,plan.N,plan.beta)
    r=plan.lam
    return (1-r)**2*(u+x.B)+2*r*(1-r)*w+r*r*v
def combine(plan,H,L,Lnew):
    # H,L: paired means. Lnew: extra independent cheap mean. Values may be vector quantities.
    if plan.m==0:return Lnew
    z=L if plan.n==0 else (plan.n*Lnew+plan.m*L)/plan.N
    return (1-plan.lam)*z+plan.lam*(H+plan.beta*(z-L))
def brute():
    rng=np.random.default_rng(122)
    tol=0.;trials=0
    for trial in range(45):
        h,l=rng.uniform(.01,6.,2);k=rng.uniform(-.98,.999)*np.sqrt(h*l);B=10.**rng.uniform(-6,1)
        x=Moments(h,l,k,B)
        a,d=rng.uniform(.4,1.),rng.uniform(1.1,2.6);C=rng.uniform(3.,19.)
        r=optimal(x,C,a,d)
        best=low(x,C,a).predicted
        for m in range(1,1+int(C/d)):
            for n in range(int((C-d*m)/a)+1):
                # Independent quadratic minimisation in t and coefficient c on the independent low mean.
                # estimator = t mean(H) + (1-t-c) mean(L) + c mean(Lnew)
                def obj(t,c):
                    return (B*(1-t)**2+(t*t*h+(1-t-c)**2*l+2*t*(1-t-c)*k)/m+
                             (l*c*c/n if n else 0.))
                if n==0:
                    val=obj(np.clip((B+(l-k)/m)/(B+(h+l-2*k)/m),0.,1.),0.)
                else:
                    Q=np.array([[B+(h+l-2*k)/m,(l-k)/m],[(l-k)/m,l/m+l/n]])
                    e=np.array([B+(l-k)/m,l/m])
                    t=np.clip(np.linalg.solve(Q,e)[0],0.,1.)
                    val=obj(t,(e[1]-Q[1,0]*t)/Q[1,1])
                best=min(best,val);trials+=1
        tol=max(tol,abs(best-risk(x,r)))
        assert r.n*a+r.m*d<=C+1.e-10
    assert tol<2.e-12
    info=dict(random_cases=45,integer_designs=trials,max_abs_error=tol)
    print(info)
    record('allocation_check',info)
if __name__=='__main__':brute()
