"""Fixed epsilon, weak coupling. Scores of the averaged Markov history.
The single-mode targets integrate out all unobserved rotations given the clean radii.
"""
from common import *
from scipy.special import i0e,i1e,ive
import action_score as sc
from systems import params,low_independent,low_path,noise
T=11
UP=np.triu_indices(T)
UT,US=UP
MULT=np.where(UT==US,1.,2.)
def factors(eps,m,clock='mixed',det=1.3):
    f={'mixed':.5,'free':0.,'locked':1.}[clock]
    g,w=np.polynomial.legendre.leggauss(20)
    a=g*.625+1.125
    r=eps*m*m*a*a
    lag=abs(np.arange(T)[:,None]-np.arange(T))
    W=(f+(1-f)*np.einsum('a,aij->ij',w*.5,np.exp(-r[:,None,None]*(1+lag))))*np.sinc(det*eps*lag/np.pi)
    V=f+(1-f)*np.dot(.5*w,np.exp(-r*.5))
    return W,V
def coefficients(m,W,V):
    c2=2**(-.5*(m+1))
    c1=m*c2
    return np.r_[.25*c1*c1*W[UP]*MULT,
        .25*c2*c2*W[UP]*MULT,
        -.5*c1*c2*W.ravel(),
        np.full(T,.5*c1*c1*(m-1)*V),
        np.full(T,-.5*m*c1*c2*V)]
def design(eps,n,seed,stress=False):
    g=np.random.default_rng(seed)
    I=g.uniform(.45,1.85,n)
    gamma=g.uniform(.055,.22,n)
    bath=g.uniform(.18,.75,n)*(1.4 if stress else 1.)
    sig=g.uniform(.018,.16,n)
    d=np.exp(-gamma*eps*.5)
    Q=.5*bath*(-np.expm1(-2*gamma*eps))
    z=np.empty((n,T+1),complex);z[:,0]=np.sqrt(I)
    e=(g.normal(size=(n,T))+1j*g.normal(size=(n,T)))*np.sqrt(Q[:,None])
    for t in range(T):z[:,t+1]=d**2*z[:,t]+e[:,t]
    x=abs(z+(g.normal(size=z.shape)+1j*g.normal(size=z.shape))*sig[:,None])**2
    return x,z,d[:,None],Q[:,None]
def raw(z,d,Q,p):
    a=z[:,:-1]
    e=z[:,1:]-a*d**2
    v=d**p*a**p
    u=d**p*a**(p-1)*e/Q
    b0=(v[:,UT]*v[:,US].conj()).real
    b1=(u[:,UT]*u[:,US].conj()).real
    b1[:,UT==US]-=2.*d**(2*p)*abs(a)**(2*p-2)/Q
    b10=(u[:,:,None]*v[:,None,:].conj()).real
    dot=(a.conj()*e).real/Q
    return block(b0,b1,b10,d,abs(a),dot,p)
def block(C00,C11,C10,d,x,dot,p):
    if p==1:
        return np.column_stack((C00,C11,C10.transpose(0,2,1).reshape(len(x),-1),d*d*x*x,d*d*dot))
    return np.column_stack((C11,C00,C10.reshape(len(x),-1),
          d**(2*p-2)*x**(2*p-4)*dot,d**(2*p-2)*x**(2*p-2)))
def ratio(k,p):
    if p==0:return np.ones_like(k)
    if p==1:return i1e(k)/i0e(k)
    return ive(p,k)/i0e(k)
def integrated(r,d,Q,p):
    # von Mises angular transition conditional on both adjacent radii.
    x=r[:,:-1];y=r[:,1:]
    k=x*y*d**2/Q
    b=ratio(k,1);b0=ratio(k,p);bm=ratio(k,p-1)
    A=d**p*x**p
    D=d**p*x**(p-1)/Q
    r1=y*b-d**2*x
    U=D*r1
    Uleft=D*(y*bm-d*d*x*b0)
    Vleft=A*b0
    diag=D*D*((y-d*d*x)**2+2*d*d*x*y*(1-b)-2*Q)
    # t<s. Strict interior powers from independent conditional phase increments.
    Z=np.ones((len(r),len(UT)))
    for t in range(T-2):
        ids=(UT==t)&(US>=t+2)
        Z[:,ids]=np.cumprod(b0[:,t+1:-1],axis=1)
    C00=Z*Vleft[:,UT]*A[:,US]
    C11=Z*Uleft[:,UT]*U[:,US]
    C00[:,UT==US]=A*A
    C11[:,UT==US]=diag
    C10=np.empty((len(x),T,T))
    C10[:,UT,US]=Z*Uleft[:,UT]*A[:,US]
    C10[:,US,UT]=Z*Vleft[:,UT]*U[:,US]
    C10[:,np.arange(T),np.arange(T)]=U*A
    return block(C00,C11,C10,d,x,r1*x/Q,p)
def labels(eps,n,seed,p,reduce=True):
    x,z,d,Q=design(eps,n,seed)
    y=integrated(abs(z),d,Q,p) if reduce else raw(z,d,Q,p)
    return x,y
def matrices(eps,m=2,clock='mixed',det=1.3):
    w,v=factors(eps,m,clock,det)
    return coefficients(m,w,v)
def logratio(a,b,d1,d2,q1,q2,m,h,chi,gain):
    # Conditional full-path log-likelihood ratio. Mean: damping half, midpoint, damping half.
    c2=2.**(-.5*(m+1))
    A=a[:,:-1]*d1;B=b[:,:-1]*d2
    e1=a[:,1:]-A*d1;e2=b[:,1:]-B*d2
    u=1j*c2*h
    exp=np.exp(1j*chi)
    amid=A+.5*m*u*exp*A.conj()**(m-1)*B
    bmid=B+.5*u*exp.conj()*A**m
    da=gain*d1*m*u*exp*amid.conj()**(m-1)*bmid
    db=gain*d2*u*exp.conj()*amid**m
    return (((da.conj()*e1).real-.5*abs(da)**2)/q1+((db.conj()*e2).real-.5*abs(db)**2)/q2).sum(1)
def likelihood_check(m):
    eps=.06
    _,a,d1,q1=design(eps,30,69511000)
    _,b,d2,q2=design(eps,30,69512000)
    # Test deterministic relative phase ramp, attenuation and independent channel conjugation.
    # Averaging over the two conjugations is legitimate under the null conditional on radii.
    t=np.arange(T)
    phase=.23*t+.09*t*t
    gain=.87
    w=gain**2*np.cos(phase[:,None]-phase)
    pred=inner(raw(a,d1,q1,m)*coefficients(m,w,gain),raw(b,d2,q2,1))
    # There is also a unary response of mode 1, removed by the final double centering.
    v=a[:,:-1]
    dot=((a[:,1:]-d1**2*v).conj()*v).real
    c=2**(-.5*(m+1))
    pred+=(-.5*gain*m*c*c*d1**(2*m)*abs(v)**(2*m-2)*dot/q1).sum(1)
    def f(h):
        total=0.
        for p in (a,a.conj()):
            for q in (b,b.conj()):
                for j in range(8):
                    phase0=phase+2*np.pi*j/8
                    lh=logratio(p,q,d1,d2,q1,q2,m,h,phase0,gain)
                    total+=np.expm1(lh)
        return total/(32*h*h)
    rich=(4*f(5.e-6)-f(1.e-5))/3.
    err=abs(pred-rich).max()/(1+abs(pred).max())
    assert err<1.e-7,(err,pred[:3],rich[:3])
    return err
def angular_check(p):
    _,a,d,q=design(.06,1,69500100)
    # Independent direct discrete Fourier integration on each transition.
    r=abs(a);x=r[:,:-1];y=r[:,1:]
    theta=np.arange(512)*(2*np.pi/512)
    h=np.exp((x*y*d**2/q).T*(np.cos(theta)-1))
    h=h/h.sum(1,keepdims=True)
    values=[]
    for i in range(T):
        for j in range(T):
            out=np.zeros((2,2),complex)
            for u in (0,1):
                for v in (0,1):
                    pre=(d[0,0]**(2*p)*x[0,i]**(p-u)*x[0,j]**(p-v)/q[0,0]**(u+v))
                    prod=1.
                    for k in range(T):
                        z=np.exp(1j*theta*p*((k<i)-(k<j)))
                        if k==i and u:z*=y[0,i]*np.exp(1j*theta)-x[0,i]*d[0,0]**2
                        if k==j and v:z*=y[0,j]*np.exp(-1j*theta)-x[0,j]*d[0,0]**2
                        prod*=np.dot(h[k],z)
                    out[u,v]=pre*prod
            if i==j:out[1,1]-=2.*d[0,0]**(2*p)*x[0,i]**(2*p-2)/q[0,0]
            values.append(out.real)
    V=np.array(values).reshape(T,T,2,2)
    dot=x*(y*(h@np.cos(theta))-d**2*x)/q
    truth=block(V[UT,US,0,0][None],V[UT,US,1,1][None],V[None,:,:,1,0],d,x,dot,p)
    a=integrated(r,d,q,p)
    err=abs(a-truth).max()/(1+abs(truth).max())
    assert err<1.e-8,err
    return err
def run_checks():
    rows=[]
    for p in (1,2,3):
        e=angular_check(p)
        h=likelihood_check(p) if p>1 else None
        x,z,d,q=design(.06,8192,69500300)
        y=integrated(abs(z),d,q,p)
        u=raw(z,d,q,p)
        ratio=y.var(0).sum()/u.var(0).sum()
        rows.append(dict(p=p,angle=e,likelihood=h,trace_ratio=ratio))
        print(rows[-1],flush=True)
    save('dynamic_check',rows)
if __name__=='__main__':run_checks()
