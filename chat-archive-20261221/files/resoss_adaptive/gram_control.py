"""Matched controls for the *two* moments in a frozen-feature learning problem.

The leading resonant surrogate is integrated before the residual is averaged.
Parameter t is dimensionless, theta=A*t. The RHS is in units of b=sqrt(K)*tau.
No model parameter from this module is used at test time.
"""
from common import *
from readrisk_core import feature,context,response,S,carriers,mask,AMP
from scipy.special import roots_legendre
from functools import lru_cache
D0=.1375*.465
VEL=(.5**2+.5*1.75+1.75**2)/3.
def constants(K):
    if K<2:raise ValueError('At least two periods required')
    return (1.-1./K**2)/12.,(1.-1./K**4)/120.
@lru_cache(None)
def integrated(m,order=24):
    """Average over clocks, phases, F*gamma, both actions and sensor scales."""
    if m not in (1,2,3):raise ValueError('Unsupported resonance')
    x,w=roots_legendre(order)
    a=1.15+.7*x
    sig=(.089+.071*x)**2
    # Use a partial tensor product with reduced peak memory.
    A=np.zeros((5,5));B=np.zeros_like(A)
    t,s,u=np.meshgrid(a,sig,sig,indexing='ij')
    t=t.ravel();s=s.ravel();u=u.ravel()
    p=np.einsum('i,j,k->ijk',w,w,w).ravel()/16.
    C=2.**(-m-1)
    for j,r in enumerate(a):
        f=context(np.sqrt(np.column_stack([r*np.ones_like(t),t])),np.column_stack([s,u]))
        H=C*(m*m*r**(m-1)*t/s+r**m/u)
        U=D0*C*(m*m*r**(m-1)*t/s**2+r**m/u**2)
        U+=.5*VEL*m*m*C*r**m*t*(s**-2+u**-2+1./(s*u))
        A+=w[j]*f.T@(f*(p*H)[:,None])
        B+=w[j]*f.T@(f*(p*U)[:,None])
    return .5*(A+A.T),.5*(B+B.T)
def prior(K,m,la,order=24):
    I,U=integrated(m,order)
    C,H=constants(K)
    M=C*I+la*H*U
    B=AMP/3.*C*I[:,0]
    return M,B
def fv(x,noise):
    """Proxy chart, conditioning on components orthogonal to the centered trend."""
    n,K,_=noise.shape
    C,H=constants(K)
    j=np.arange(K)
    alpha=(j-.5*(K-1))/K**1.5
    s=np.einsum('nki,k->ni',noise,alpha)
    v=np.diff(noise,axis=1)-s[:,None,:]/(K**1.5*C)
    a=np.clip(.25*np.mean(abs(v)**2,axis=1),.018**2,.16**2)
    z=x+noise.mean(1)
    z=z/np.maximum(1.,abs(z)/1.6)
    return z,a,s
@lru_cache(None)
def momentvec(K):
    k=np.arange(1,K+1)
    beta=k*(K-k)/(2.*K**1.5)
    return beta
def matched(d,m,la):
    K=d[7].shape[1]
    x=(d[0]-1j*d[1])/np.sqrt(2.)
    sig=d[6]
    a=sig**2
    D=d[2]*d[3]
    dt=np.sqrt(la)/K
    beta=momentvec(K)
    heat=np.einsum('nklj,k->nlj',d[7],beta)
    temp=np.sqrt(2.*D/S)*np.einsum('nlj,lj->nl',heat,carriers(m))
    v=1j*x*d[5]
    t=np.einsum('nklj,k->nl',d[8],beta)/np.sqrt(S)
    y=dt*(temp+v*t)
    e=(d[9][:,:,:,0]+1j*d[9][:,:,:,1])*sig[:,None,:]
    z,b,s=fv(x,e)
    r=response(x,m)
    shared=mask(d)
    C,H=constants(K)
    def law(u,vv):
        weight=response(u,m)/vv
        wc=(weight.conj()*v).real
        I=C*(weight.conj()*r).real.sum(1)
        K0=C*(abs(weight)**2*a).sum(1)
        J=(D*abs(weight)**2+wc*wc).sum(1)+2.*shared*wc.prod(1)
        V=K0+la*H*J
        g=(weight.conj()*(s+y)).real.sum(1)
        return dict(I=I,V=V,F=context(u,vv),g=g,K0=K0,
           sensor=(weight.conj()*s).real.sum(1))
    return law(x,a),law(z,b)
def coefs(d,m,la,t,Z,deriv):
    """Base simulated moments, and three different controls of known expectation."""
    K=d[7].shape[1]
    v,p=matched(d,m,la)
    b=la/np.sqrt(K)
    M,B=prior(K,m,la)
    q=.5*(1.-t*t)
    outer=lambda f:f[:,:,None]*f[:,None,:]
    Gv=outer(v['F'])
    Gp=outer(p['F'])
    A=outer(Z)
    T=AMP*q[:,None]*deriv/b
    S0=Gv*v['V'][:,None,None]
    X0=v['F']*v['I'][:,None]
    Xp=p['F']*p['I'][:,None]
    baseS=S0-M
    baseT=AMP*X0/3.-B
    condS=Gp*(p['g']**2-p['V'])[:,None,None]
    condT=AMP*(q-1./3.)[:,None]*Xp
    # Conditional covariance term retaining the observed sensor projection
    # as fixed. The remaining part integrates the resonant process impulses.
    procS=Gp*(p['g']**2-p['V']-p['sensor']**2+p['K0'])[:,None,None]
    firstS=Gv*(v['g']**2-v['V'])[:,None,None]
    firstT=AMP*(q-1./3.)[:,None]*X0
    ctrS=dict(static=baseS,leading=firstS,orthogonal=condS,process=procS)
    ctrT=dict(static=baseT,leading=firstT,orthogonal=condT)
    return A,T,ctrS,ctrT

def check_q():
    rows=[]
    for m in (1,2,3):
        for K in (3,12,48,512):
            k=np.arange(K)
            c,h=constants(K)
            alpha=(k-.5*(K-1))/K**1.5
            beta=np.array([alpha[l+1:].sum()for l in range(K)])
            err=max(abs(alpha.sum()),abs((alpha**2).sum()-c),abs((beta**2).sum()/K**2-h),abs(momentvec(K)-beta).max())
            M,B=prior(K,m,1.)
            a,b=prior(K,m,1.,36)
            ref=max(abs(M-a).max()/abs(M).max(),abs(B-b).max()/abs(B).max())
            assert err<1.e-12 and ref<1.e-9 and np.linalg.eigvalsh(M)[0]>.01
            rows.append(dict(K=K,m=m,weights=err,integration=ref,eigen=np.linalg.eigvalsh(M)[0]))
    print(max(x['integration']for x in rows))
    save('gram_quad',rows)
if __name__=='__main__':check_q()
