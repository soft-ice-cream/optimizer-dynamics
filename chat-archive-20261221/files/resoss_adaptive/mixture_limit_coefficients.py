"""Independent small-c check of the Wiener-chaos information corrections."""
from common import *
import mixture_limit as mix
from math import pi
from functools import lru_cache
from scipy.special import softmax

def exact(m):
    # Integrate squared cubic tensors as polynomials in radii and inverse
    # sensor scales, with exact rationals and analytic prior moments.
    import sympy as sp
    q=sp.Rational
    u,v,s,t=sp.symbols('u v s t')
    def mid(a,b,j):return (b**(j+1)-a**(j+1))/(j+1)/(b-a)
    D=lambda j:mid(q(18,100),q(75,100),j)*mid(q(55,1000),q(22,100),j)
    V=lambda j:mid(q(1,2),q(7,4),j)
    weights=(D(2)-D(1)**2,)*2+(V(4)-V(2)**2,V(4)/4)
    a,b=u*s,m*v*t
    M=sp.diag(0,0,a*a,b*b)
    M[2,3]=M[3,2]=a*b/2
    H=sp.zeros(4);H[2,3]=H[3,2]=a*b
    mats=(sp.diag(s*s,0,s*s,0),sp.diag(0,t*t,0,t*t),M,H)
    # Common factor 2^(-(m+1)/2) removed and averaged over sin^2, cos^2.
    r1=m*u**(m-1)*v*s;r2=u**m*t
    raw=sym=loss=0
    for r in (sp.Matrix([-r1,r2,0,0]),sp.Matrix([0,0,r1,r2])):
        T={}
        for mat,w in zip(mats,weights):
            h=mat*r
            loss+=w*h.dot(h)
            for i in range(4):
                for j in range(4):
                    for k in range(4):
                        T[i,j,k]=T.get((i,j,k),0)+w*h[i]*mat[j,k]
        raw+=sum(x*x for x in T.values())
        sym+=sum((x+T[j,k,i]+T[k,i,j])**2/9 for (i,j,k),x in T.items())
    def integrate(y):
        total=0
        for (a,b,c,d),w in sp.Poly(y,u,v,s,t).terms():
            assert all(k%2==0 for k in (a,b,c,d))
            z=w
            for k in (a,b):z*=mid(q(45,100),q(185,100),k//2)
            for k in (c,d):z*=mid(q(18,1000),q(16,100),-k)
            total+=z
        return total/(2**(m+2))
    r=integrate(raw);s0=integrate(sym);h=integrate(loss)
    linear=(691*s0+19*r)/53222400
    even=17*r/58060800
    lost=17*h/20160
    assert 0<even<linear and 0<s0<=r
    return dict(raw=r,sym=s0,linear=linear,even=even,share=even/linear,lost=lost)
def factors(x,m,sig):
    u=x[0];v=x[1];a=abs(u)/sig[0];b=m*abs(v)/sig[1]
    M=np.zeros((4,4,4))
    M[0,0,0]=M[0,2,2]=1./sig[0]**2
    M[1,1,1]=M[1,3,3]=1./sig[1]**2
    M[2,2,2]=a*a;M[2,3,3]=b*b
    M[2,2,3]=M[2,3,2]=a*b/2.
    M[3,2,3]=M[3,3,2]=a*b
    def mom(a,b,k):return (b**(k+1)-a**(k+1))/(k+1)/(b-a)
    var=mom(.18,.75,2)*mom(.055,.22,2)-(.465*.1375)**2
    h=mom(.5,1.75,4)
    p=np.array([var,var,h-mix.V0**2,.25*h])
    R=mix.averaged(x[None],m)[0]*x.conj()/abs(x)
    r=np.r_[R.real/sig,R.imag/sig]
    T=np.einsum('s,sa,sbc->abc',p,M@r,M)
    return T,np.r_[R.real,R.imag]
def chaos(z,a,d,T):
    Z=z.reshape(-1,4)
    u=np.einsum('j,nja->na',a*d,z)
    diag=np.einsum('j,nja->na',a*a*d,z)
    def brown(w):
        return np.einsum('j,nja,njb->nab',w,z,z)-w.sum()*np.eye(4)
    eq=np.einsum('na,abc,nbc->n',u,T,brown(a))
    correction=2.*diag@np.einsum('aac->c',T)
    even=np.einsum('na,abc,nbc->n',u,T,brown(a*(d==0.)))
    return -.5*(eq-correction),-.5*even

def check(m,J=24):
    # Fix a regular point, compare the cylindrical score expansion without
    # taking any numerical derivatives of posterior weights.
    x=np.array([.97*np.exp(.25j),1.13*np.exp(.36j)])
    sig=np.array([.13,.15])
    r=abs(x)*np.array([1.,m])
    T,R=factors(x,m,sig)
    sym=(T+T.transpose(1,2,0)+T.transpose(2,0,1))/3.
    a=1./(pi*np.arange(1,J+1))**2
    d=-2.*np.sqrt(2.)*a*(np.arange(1,J+1)%2)
    u=(T*T).sum();v=(sym*sym).sum()
    A=np.sum(a*a*d*d);B=np.sum(a**4*d*d)
    coeff=(3.*B*v+(A*(a*a).sum()-B)*u)*.5
    even=.5*u*A*np.sum(a[d==0.]**2)
    draws=[];n=2048
    for k in range(32):
        z=np.random.default_rng(1975100000+m*100+k).normal(size=(n,J,4))
        h,t=chaos(z,a,d,T)
        draws.append([np.mean(h*h)/coeff,np.mean(t*t)/even,np.mean(t*h)/even])
    data=np.array(draws)
    out=[dict(m=m,key=key,ref=goal,ratio=z.mean(),se=z.std(ddof=1)/np.sqrt(len(z)))for key,goal,z in zip(
         ('linear','even','orthogonal'),(coeff,even,even),data.T)]
    n=256
    z=z[:n];h=h[:n];t=t[:n]
    zphys=z*np.tile(sig,2)
    frozen=lambda u:np.broadcast_to(u,(n,len(u)))
    nodes,prior=mix.grid(3,5,'both')
    def score(nodes,logprior,odd):
        v=mix.evidence(zphys,c*a,d,frozen(R),frozen(r),frozen(sig**2),nodes,odd)
        return np.sum(softmax(v[:,:,0]+logprior,axis=1)*v[:,:,1],axis=1)
    err=[]
    for c in (1.e-3,1.e-4,1.e-5):
        g=score(nodes,prior,False)
        linear=score(*mix.grid(flag='linear'),False)
        odd=score(nodes,prior,True)
        h1=(g-linear)/(c*c)
        t1=(g-odd)/(c*c)
        err.append(dict(m=m,c=c,linear=np.linalg.norm(h1-h)/np.linalg.norm(h),even=np.linalg.norm(t1-t)/np.linalg.norm(t)))
    return out,err

def run():
    ratios=[];errs=[];summ=[]
    for m in (1,2,3):
        a=exact(m)
        print(m,{k:float(v)for k,v in a.items()})
        summ.extend(dict(m=m,key=k,exact=str(v),value=float(v))for k,v in a.items())
        b,c=check(m)
        ratios+=b;errs+=c
        print(b,c,flush=True)
    assert max(v['linear']for v in errs if v['c']==1.e-5)<.01
    assert max(v['even']for v in errs if v['c']==1.e-5)<.01
    save('mixture_limit_coefficients',summ)
    save('mixture_limit_wick_mc',ratios)
    save('mixture_limit_wick_check',errs)
if __name__=='__main__':run()
