"""Finite, nonlinear conditional-probability check of the endpoint expansion.

A discrete collection of nonlinear process paths is fixed before simulating
the independent Gaussian sensors. Only in this auxiliary check is the
latent process prior replaced by a finite distribution.
"""
from common import np,save
from math import exp,sqrt,pi,cos,sin
from period_core import draws,njit,S,quadrature
from period_bounded import derivatives,simulate
from posterior_gate import AMP
from scipy.special import softmax
from numpy.polynomial.legendre import leggauss

@njit
def _jets(q0,p0,F,gam,det,nu,sig,xi,clock,err,m,tau,t,coef):
    n,K=xi.shape[:2]
    h=tau/(K*S)
    out=np.zeros((n,K,2,4),np.complex128)
    x=np.zeros((2,4));v=np.zeros((2,4))
    a=np.empty(2);b=np.empty(2)
    for i in range(n):
        x.fill(0.);v.fill(0.)
        for l in range(2):
            x[l,0]=q0[i,l];v[l,0]=p0[i,l]
            a[l]=exp(-2.*gam[i,l]*h)
            b[l]=sqrt(F[i,l]*(1.-a[l]*a[l]))
        for k in range(K):
            for j in range(S):
                g=derivatives(x[0,0],x[1,0],m)
                q1=x[0,1];q2=x[1,1]
                p1=x[0,2];p2=x[1,2]
                r1=x[0,3];r2=x[1,3]
                wh=h*(.5 if k==0 and j==0 else 1.)
                for l in range(2):
                    for u in range(4):
                        out[i,k,l,u]+=x[l,u]*complex(coef[l,0,j],coef[l,1,j])
                    f=g[l]
                    first=g[2+l]*q1+g[3+l]*q2
                    second=(g[2+l]*p1+g[3+l]*p2+
                            g[5+l]*q1*q1+2.*g[6+l]*q1*q2+g[7+l]*q2*q2)
                    v[l,0]=a[l]*(v[l,0]-wh*t*f)+b[l]*xi[i,k,l,j]
                    v[l,1]=a[l]*(v[l,1]-wh*(f+t*first))
                    # Jets of order 2 and 3 below are evaluated only at zero.
                    if t==0.:
                        v[l,2]=a[l]*(v[l,2]-2.*wh*first)
                        v[l,3]=a[l]*(v[l,3]-3.*wh*second)
                    angle=2.*pi*(1. if l==0 else m)/S+det[i,l]*h+nu[i,l]*sqrt(h)*clock[i,k,l,j]
                    c=cos(angle);s=sin(angle)
                    for u in range(4):
                        x[l,u],v[l,u]=c*x[l,u]+s*v[l,u],c*v[l,u]-s*x[l,u]
    return out

def audit(m,K,c,seed,n=64,pool=4,order=16):
    tau=c/K
    b=c/np.sqrt(K)
    rng=np.random.default_rng(seed+10)
    d=draws(n*pool,K,m,seed)
    # Real physical process paths with common initial condition and sensor
    # scales inside each finite latent pool.
    for a in d[:2]:a[:]=np.repeat(a[::pool],pool,axis=0)
    d[6][:]=np.repeat(rng.uniform(.10,.16,(n,2)),pool,axis=0)
    d[9].fill(0.)
    coeff=quadrature(m)
    evaluate=lambda t:_jets(*d,m,tau,t,coeff)
    value=evaluate(0.)
    s=d[6][:,None,:]
    flat=lambda x:x.reshape(n,pool,-1)
    F=value[:,:,:,0]
    selected=rng.integers(0,pool,n)
    y=F[np.arange(n)*pool+selected]
    y=y+s[::pool]*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))
    e=flat((np.repeat(y,pool,axis=0)-F)/s)
    dot=lambda u,v:np.sum((u.conj()*v).real,axis=2)
    prob=softmax(-.5*dot(e,e),axis=1)
    mean=lambda x:(prob*x).sum(1)
    J,H,G=[flat(value[:,:,:,i]/s)for i in (1,2,3)]
    U=dot(J,e);D=dot(J,J)
    S0=mean(U)
    Q=mean(U*U-D+dot(H,e))
    V=mean(U**3-3.*U*D)
    full=V+mean(3.*(U*dot(H,e)-dot(J,H))+dot(G,e))
    def logratio(t):
        q=evaluate(t)
        h=flat((q[:,:,:,0]-F)/s)
        first=flat(q[:,:,:,1]/s)
        log=dot(h,e)-.5*dot(h,h)
        inc=mean(np.expm1(log))
        tangent=mean(np.exp(log)*dot(first,e-h))
        return inc,tangent,q
    pos=logratio(AMP);neg=logratio(-AMP)
    y0=simulate(d,m,0.,tau)[0]
    yp=simulate(d,m,AMP,tau)[0]
    yn=simulate(d,m,-AMP,tau)[0]
    forward=max(abs(u-v).max()for u,v in [(F,y0),(pos[2][:,:,:,0],yp),(neg[2][:,:,:,0],yn)])
    x,w=leggauss(order)
    uni=np.zeros(n);inter=np.zeros(n)
    for a,v in zip(x,w):
        inc,dert,_=logratio(AMP*a)
        uni+=.5*v*inc
        inter+=.5*AMP*v*dert
    P,M=pos[0],neg[0]
    D0=.5*(P-M);C=.5*(P+M)
    f=.5*(np.log1p(P)-np.log1p(M))
    eta=np.tanh(f)
    ystar=D0/(1.+uni)
    delta_M=(C-uni)/(1.+uni)
    rms=lambda u:np.sqrt(np.mean(u*u))
    a=AMP
    first=a*S0
    moments=dict(
        f=(f,first,a**3*(V/6.-S0*Q/2.+S0**3/3.)),
        eta=(eta,first,a**3*(V/6.-S0*Q/2.)),
        target=(ystar,first,a**3*(V/6.-S0*Q/6.)),
        calibration=(ystar-eta,np.zeros(n),a**3*S0*Q/3.),
        weight=(delta_M,np.zeros(n),a**2*Q/3.))
    vals=dict(m=m,K=K,c=c,n=n,pool=pool,seed=seed,b=b,forward=forward,
              interpolation=max(abs(D0-inter)),ratio=max(abs(ystar/(1.+delta_M)-eta)),
              active=(1./np.sum(prob**2,axis=1)).mean(),third=rms(V-full)/b**3)
    for k,(obs,l,h) in moments.items():
        vals[k+'_rms']=rms(obs)
        vals[k+'_first']=rms(obs-l)
        vals[k+'_next']=rms(obs-l-h)
        vals[k+'_relative']=rms(obs-l-h)/rms(obs-l)
        if k in ('f','eta','target'):
            vals[k+'_complete']=rms(obs-l-h-a**3*(full-V)/6.)
    if not np.isfinite(list(vals.values())).all():raise ArithmeticError('Nonfinite endpoint check.')
    assert forward<1.e-10 and vals['ratio']<1.e-12 and vals['interpolation']<1.e-8,vals
    return vals

def run():
    rows=[]
    for c in (.03,.1,.3):
        for m in (1,2,3):
            for K in (12,48,192):
                r=audit(m,K,c,2540000000+1000*len(rows))
                rows.append(r)
                print(m,K,c,*[f'{r[k]:.4g}'for k in
                   ('interpolation','f_relative','eta_relative','target_relative','calibration_relative','weight_relative')],flush=True)
            save('ends_audit_likelihood',rows)
if __name__=='__main__':run()
