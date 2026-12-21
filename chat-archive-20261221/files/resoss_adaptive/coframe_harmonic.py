"""Retain the leading oscillatory forcing as a zero-mean stochastic control.

The sample includes a first variation of the raw moment. Its expectation
needs just one extra clock harmonic at a time. A quadratic oscillatory
term is not silently dropped from the true moment target.
"""
from coframe_labels import *
from math import comb
def modes(d):return np.r_[np.arange(-2*d.m,0,2),np.arange(2,2*d.m+1,2)]
def wave(z,t,d):
    # Fourier coefficients of the exact one-microstep polynomial update
    # away from dc; still valid as a control outside the polynomial regime.
    n,K=z.shape[:2];m=d.m
    g,_=d.factors
    out=np.zeros((n,K,2,2*m+1),complex)
    out[:,:,0,m-1]=.5*(1.-g[0])*z[:,:,0].conj()
    out[:,:,1,0]=.5*(1.-g[1])*z[:,:,1].conj()
    x,y=z[:,:,0],z[:,:,1]
    amp=1j*d.h*2.**(-.5*(m+1))*(g*t)
    for l in (0,1):
        p,q=(m,0) if l else (m-1,1)
        for a in range(p+1):
            for b in range(q+1):
                j=((2*a-p)+m*(2*b-q)-(m if l else 1))//2
                if j==0:continue
                u=comb(p,a)*(x**a)*(x.conj()**(p-a))
                v=(y**b)*(y.conj()**(q-b))
                out[:,:,l,j+m]+=amp[:,l,None]*(1 if l else m)*u*v
    out[:,:,1]*=phasor(d.h*d.detune)
    return np.concatenate([out[:,:,:,:m],out[:,:,:,m+1:]],axis=3)
def coefficients(g,t,d):
    mid=.5*(g['pos'][:,1:]+g['pos'][:,:-1])
    F=wave(mid,t,d)
    return g['A']@F+g['B']@F[:,:,:,::-1].conj()
@njit
def _phase(c,vol,m):
    # H[k,n]=sum_s exp(i*n*(2pi*s/S + phi_ks)).
    n,K=c.shape[:2]
    H=np.zeros((n,K,2*m),np.complex128)
    for i in range(n):
        p=0.
        for k in range(K):
            for j in range(S):
                z=2.*(2.*pi*j/S+p)
                a=complex(cos(z),sin(z));val=a
                for l in range(m):
                    H[i,k,l+m]+=val
                    val=val*a
                p+=vol*c[i,k,j]
            for l in range(m):H[i,k,l]=H[i,k,2*m-1-l].conjugate()
    return H
def random(q,D,c,d):
    H=_phase(c,d.nu*np.sqrt(d.h),d.m)
    return stack(phasor(q['phi'][:,-1,None]*d.freq)*np.einsum('nkir,nkr->ni',D,H))
@lru_cache(None)
def average(d,alpha):
    j=np.arange(S)[None,:,None]
    t=d.h*(j+S*np.arange(d.K)[:,None,None])
    w=modes(d)[None,None,:]
    r=-.5*d.nu**2*((d.tau-t)*alpha**2+t*(alpha+w)**2)
    return (np.exp(r+1j*(2.*np.pi/S)*j*w)).sum(1)
def theory(g,D,d):
    f=d.freq
    mean=np.zeros((len(D),2),complex)
    H=np.zeros((len(D),2,2),complex);J=np.zeros_like(H)
    r=g['pos'][:,-1]
    for i in range(2):
        def moment(a):return np.einsum('nkr,kr->n',D[:,:,i],average(d,a))
        mean[:,i]=moment(f[i])
        for j in range(2):
            H[:,i,j]=moment(f[i]-f[j])*r[:,j].conj()
            J[:,i,j]=moment(f[i]+f[j])*r[:,j]
    return stack(mean),real_moment(H+H.conj().transpose(0,2,1),J+J.transpose(0,2,1))
def cross(u,v):return outer(u,v)+outer(v,u)
def transform(a,m,r):
    W=a['W']
    return vector((W@m[:,:,None])[:,:,0],W@(r-cross(m,a['m']))@W.transpose(0,2,1))
def sample(a,q,g,D,c,d):
    v=measured(q,g,d);x=random(q,D,c,d)
    return transform(a,x,cross(x,v))
def addition(g,a,t,d):
    D=coefficients(g,t,d)
    active=transform(a,*theory(g,D,d))
    return D,active
def check():
    from numpy.polynomial.hermite_e import hermegauss
    rows=[]
    for m in (1,2,3):
        for K in (1,4,12):
            s=3602200000+100*m+K
            d=Spec(m=m,K=K,heat=.8)
            z,t=conditions(5,s)
            e,c=draws(len(t),d,s+50)
            g,a=setup(z,t,d)
            q=physical(z,t,e,c,d)
            y=.5*(g['pos'][:,1:]+g['pos'][:,:-1])
            F=wave(y,t,d)
            D,v=addition(g,a,t,d)
            ph=np.cumsum(c.reshape(len(z),-1),axis=1).reshape(c.shape)-c
            arg=d.nu*np.sqrt(d.h)*ph+2.*np.pi/S*np.arange(S)
            heat=phasor(arg[:,:,:,None]*modes(d))
            err=abs(heat.sum(2)-_phase(c,d.nu*np.sqrt(d.h),d.m)).max()
            # Direct angular quadrature of the nonlinear polynomial kick.
            u=phasor(d.freq*(2.*pi/64.)*np.arange(64)[:,None])
            X=y[:,:,None,:]*u
            aa,bb=(X.real*np.sqrt(2.)).transpose(3,0,1,2)
            f=np.stack([m*aa**(m-1)*bb,aa**m],axis=-1)
            dl=d.factors[0]*(X.imag+d.h*t[:,None,None,:]*f/np.sqrt(2.))
            f=(X.real+1j*dl)*u.conj()*phasor(np.array([0.,d.detune*d.h]))
            p=phasor((2.*pi/64.)*np.arange(64)[:,None]*modes(d))
            coeff=np.einsum('nksl,sj->nklj',f,p.conj())/64.
            coef=abs(coeff-F).max()
            G=np.einsum('nklr,nksr->nkl',coeff,heat)
            raw=measured({**q,'heat':G},g,d)-stack(g['pos'][:,-1]*phasor(q['phi'][:,-1,None]*d.freq))
            sim=abs(random(q,D,c,d)-raw).max()
            # Average linear cross terms by conditional GH given phi_T.
            # Conditional bridge variance nu^2 s (tau-s) / tau.
            h,w=hermegauss(100);w/=np.sqrt(2.*np.pi)
            r=np.arange(S*K)*d.h
            phi=h*d.nu*np.sqrt(d.tau);fr=phasor(phi[:,None]*d.freq)
            phase=2.*pi/S*np.arange(S*K)[None,:]+phi[:,None]*r/d.tau
            A=phasor(phase[:,:,None]*modes(d))*np.exp(-.5*d.nu**2*(r[:,None]*(1.-r[:,None]/d.tau))*modes(d)**2)
            B=A.reshape(len(w),K,S,-1).sum(2)
            x=stack(np.einsum('nklr,tkr->ntl',D,B)*fr)
            u=stack(g['pos'][:,-1,None,:]*fr)
            mu=np.einsum('t,ntl->nl',w,x);M=np.einsum('t,ntij->nij',w,cross(x,u))
            moment=abs(v-transform(a,mu,M)).max()
            row=dict(m=m,K=K,phase=err,coef=coef,sample=sim,moment=moment)
            print(row,flush=True);rows.append(row)
            assert max(err,coef,sim,moment)<1.e-9
    save('coframe_harmonic_check',rows)
if __name__=='__main__':check()
