"""Finite-window controls. Project out a Gaussian slope, retain its complement.

An effective-noise model is used only in a centered static control. Conditional
Gaussian quadratic moments do not require a correct likelihood for the simulator.
"""
from gram_control import *

@lru_cache(None)
def law(K,m,la,order=20,rate=1.):
    """Integrate the static controls with O(order^3) work.

    Mode actions and sensor variances are independent conditional on the
    clock speed. Integrate the shared detuning/temperature surrogate first.
    """
    C,H=constants(K)
    H*=la
    M=np.zeros((5,5));B=np.zeros(5)
    x,w=roots_legendre(order)
    t,s=np.meshgrid(1.15+.7*x,(.089+.071*x)**2,indexing='ij')
    a=t.ravel();s=s.ravel()
    weight=np.outer(w,w).ravel()*.25
    # A separate intercept in mode 1; both sets of contexts add linearly.
    c=2.**(-m-1)
    for v,omega in zip(1.125+.625*x,.5*w):
        def terms(freq,mode):
            z=s+rate*la*(2.*D0+(freq*v)**2*a)/(6.*K*K)
            f=np.zeros((len(a),5))
            if mode==0:f[:,0]=1.
            f[:,mode+1]=np.tanh((a-1.15)/.4)
            f[:,mode+3]=np.tanh(.8*np.log(z/.07**2))
            def get(y):
                u=weight*y
                return u.sum(),u@f,f.T@(f*u[:,None])
            return z,get
        l,p=terms(1.,0)
        r,q=terms(m,1)
        def join(i,j):
            a,b,t=i;d,e,u=j
            y=np.outer(b,e)
            return b*d+e*a,t*d+u*a+y+y.T
        Z=q(np.ones_like(a))
        R=q(a)
        E=p(a**m)
        d1,u1=join(p(m*m*a**(m-1)/l),R)
        d2,u2=join(E,q(1./r))
        U=join(p(m*m*a**(m-1)*(C*s+H*D0)/l**2),R)[1]+join(E,q((C*s+H*D0)/r**2))[1]
        V=join(p(a**m/l**2),R)[1]+join(E,q(a/r**2))[1]+join(p(a**m/l),q(a/r))[1]
        B+=omega*c*(d1+d2)*AMP*C/3.
        M+=omega*c*(U+.5*H*v*v*m*m*V)
    return (M+M.T)*.5,B

def static(d,m,la,rate=1.):
    K=d[7].shape[1]; C,H=constants(K)
    x=(d[0]-1j*d[1])/np.sqrt(2.)
    D=d[2]*d[3];sig=d[6]
    nu=d[5]
    s=sig**2
    z=s+rate*la*(2.*D0+(nu*abs(x))**2)/(6.*K*K)
    F=context(x,z)
    r=response(x,m)
    k=r/z
    I=C*(k.conj()*r).real.sum(1)
    a=(k.conj()*(1j*x*nu)).real
    v0=(C*s*abs(k)**2).sum(1)
    v1=(D*abs(k)**2+a*a).sum(1)+2.*mask(d)*a.prod(1)
    V=v0+la*H*v1
    return F,I,V

@lru_cache(None)
def temporal(K):
    C,H=constants(K)
    alpha=(np.arange(K)-.5*(K-1))/K**1.5
    beta=momentvec(K)
    # Endpoint Brownian random walk approximation, no unobserved future data.
    cov=np.r_[0.,np.cumsum(beta[:-1])]
    return alpha,beta,cov
def gaussian(d,m,la):
    """Per-mode complex local coordinates, covariance of slope, normalized slope."""
    K=d[7].shape[1];C,H=constants(K)
    z=(d[0]-1j*d[1])/np.sqrt(2.)
    a=abs(z);u=z/a
    D=d[2]*d[3];sig=d[6]
    nu=d[5]
    eps=la/K**2
    alpha,beta,cov=temporal(K)
    temp=np.sqrt(2.*D/S)[:,None,:]*np.einsum('nklj,lj->nkl',d[7],carriers(m))
    clock=1j*(z*nu)[:,None,:]*np.sum(d[8],3)/np.sqrt(S)
    # Exclude the impulse of the current period.
    w=np.zeros_like(clock)
    w[:,1:]=np.cumsum(temp[:,:-1]+clock[:,:-1],axis=1)*np.sqrt(eps)
    w+=sig[:,None,:]*(d[9][:,:,:,0]+1j*d[9][:,:,:,1])
    f=np.einsum('nki,k->ni',w,alpha)
    noise=sig*sig
    rad=C*noise+la*H*D
    cc=(a*nu)
    tang=rad+la*H*cc**2
    off=la*H*mask(d)*cc.prod(1)
    l=f*u.conj()
    ai=l.real/rad
    bi=(tang[:,::-1]*l.imag-off[:,None]*l.imag[:,::-1])/(tang.prod(1)-off**2)[:,None]
    # Projection on the complete 4-dimensional matched slope.
    sw=noise*(ai+1j*bi)*u
    c=D*(ai+1j*bi)+1j*cc*(cc*bi+mask(d)[:,None]*(cc*bi)[:,::-1])
    proj=alpha[None,:,None]*sw[:,None,:]+(eps*cov)[None,:,None]*(c*u)[:,None,:]
    xi=w-proj
    return z,u,w,f,rad,tang,off,xi

def latent(d,m,la,check=False):
    z,u,w,f,rad,tang,off,v=gaussian(d,m,la)
    K=d[7].shape[1];C,H=constants(K)
    x=z+v.mean(1)
    x/=np.maximum(1.,abs(x)/1.6)
    raw=.25*np.mean(abs(np.diff(v,axis=1))**2,axis=1)
    b=np.clip(raw,.018**2,.16**2)
    F=context(x,b)
    R=response(x,m)/b
    g=(f.conj()*R).real.sum(1)
    I=C*(response(z,m).conj()*R).real.sum(1)
    local=R*u.conj()
    V=(rad*local.real**2+tang*local.imag**2).sum(1)+2.*off*local.imag.prod(1)
    if check:
        residual=np.einsum('nkl,k->nl',v,temporal(K)[0])
        assert abs(residual).max()<1.e-9 and np.all(V>0.)
    return F,g,I,V
def correction(d,m,la,t,rate=1.,qc=False):
    K=d[7].shape[1]
    M,B=law(K,m,la,rate=rate)
    E,k,U=static(d,m,la,rate)
    F,g,h,V=latent(d,m,la,qc)
    q=.5*(1.-t*t)
    A=E[:,:,None]*E[:,None,:]*U[:,None,None]-M
    X=F[:,:,None]*F[:,None,:]*(g*g-V)[:,None,None]
    W=AMP/3.*E*k[:,None]-B
    R=AMP*(q-1./3.)[:,None]*F*h[:,None]
    return A,X,W,R

def check():
    from period_core import draws
    rows=[]
    for K,m,la in [(K,m,la)for m in (1,2,3)for K,la in [(12,.03),(12,1.),(48,1.),(48,8.64),(512,.1)]]:
        a,b=law(K,m,la)
        M,B=law(K,m,la,30)
        A,T=prior(K,m,la)
        r,w=law(K,m,la,24,0.)
        e=max(abs(a-M).max()/abs(M).max(),abs(b-B).max()/abs(B).max())
        h=max(abs(r-A).max()/abs(A).max(),abs(w-T).max()/abs(T).max())
        s=3071000000+m*100000+K*100+int(la*10)
        v=draws(64,K,m,s)
        E,k,U=static(v,m,la,0.)
        p,q=matched(v,m,la)
        f,g,j,o=latent(v,m,la,True)
        t=(v[0]-1j*v[1])/np.sqrt(2.)
        R=response(t,m)/v[6]**2
        z,u,x,y,rad,tan,off,w=gaussian(v,m,la)
        norm=R*u.conj()
        X=abs((R.conj()*y).real.sum(1)-p['g']).max()
        Y=abs((norm.real**2*rad+norm.imag**2*tan).sum(1)+2.*off*norm.imag.prod(1)-U).max()
        z=max(abs(U-p['V']).max(),abs(k-p['I']).max(),abs(E-p['F']).max(),X,Y)
        rows.append(dict(K=K,m=m,la=la,factor=h,refine=e,quad=z))
    print({k:max(x[k]for x in rows) for k in ('factor','refine','quad')})
    assert all(max(x['factor'],x['refine'])<1.e-8 and x['quad']<1.e-6 for x in rows)
    save('gram_sensor_check',rows)
if __name__=='__main__':check()
