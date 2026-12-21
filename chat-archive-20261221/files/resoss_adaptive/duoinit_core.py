"""Exact shared tangent scores for the bounded two-gain physical simulator.

One state/covariance sweep and one reverse sweep compute all six directional
scores (two gains, four initial coordinates). See 双参数初态得分.md for the
reverse affine identity, score definitions and boundary conditions.
"""
from common import np
from numba import njit
from math import sin,cos,sqrt,exp,pi
from period_core import S,TAU,draws,quadrature
from period_shift import mask
from period_bounded import derivatives
from period_tangent import _observe,_pull
from duoinit_law import static_law

LO=np.sqrt(.45)
HI=np.sqrt(1.85)

def _flag(data,shared):
    pairs=mask(data)
    if shared is None:return pairs
    shared=np.asarray(shared,dtype=np.bool_)
    if shared.shape!=pairs.shape or np.any(shared&~pairs):
        raise ValueError("Shared clocks must have identical innovations.")
    return shared

def _weight(rate,K,eps):
    a=2.*np.arcsinh(.5*np.sqrt(eps*rate))
    return np.expm1(-a)*np.expm1(-(K-1)*a)/((1.+np.exp(-K*a))*rate)

def initial_fields(data,m,tau=TAU,*,shared=None,width=1.):
    """Return v[n,mode,gain] in complex coordinates and div_X v[n,gain]."""
    q,p,F,gam,det,nu,sig=data[:7]
    if m not in (1,2,3) or width<=0. or tau<=0.:
        raise ValueError("Invalid design, width or duration.")
    K=data[7].shape[1]
    eps=tau/K
    pair=_flag(data,shared)
    x=(q-1j*p)/np.sqrt(2.)
    r=np.abs(x)
    if r.min()<LO-1.e-12 or r.max()>HI+1.e-12:
        raise ValueError("Initial-state transport requires the uniform annulus prior.")
    unit=x/r
    psi=unit[:,1]*unit[:,0].conj()**m
    amp=2.**(-.5*(m+1))*np.column_stack([m*r[:,0]**(m-1)*r[:,1],r[:,0]**m])
    rad_rate=F*gam/sig**2
    radial_gain=.5*eps+_weight(rad_rate,K,eps)
    d=2.*np.arcsinh(.5*np.sqrt(eps*rad_rate))
    precision=np.exp(-d)*(-np.expm1(-2*K*d))/((-np.expm1(-d))*(1.+np.exp(-(2*K+1)*d))*sig**2)
    beta=np.sqrt(precision)/width
    lo=np.exp(-(r-LO)*beta)
    hi=np.exp(-(HI-r)*beta)
    cut=(1.-lo)*(1.-hi)/(1.+lo*hi)
    deriv=beta*(lo-hi)/(1.+lo*hi)
    sign=np.array([-1.,1.])
    radial=sign*amp*radial_gain*psi.imag[:,None]
    radial_div=radial*(deriv+cut*np.array([m,1.])/r)
    # Tangential 2x2 matrix function. Independent clocks remain diagonal.
    c=r*nu/sig
    diag=rad_rate+c*c
    tang=np.zeros((len(x),2,2))
    tang[:,0,0],tang[:,1,1]=_weight(diag,K,eps).T
    if pair.any():
        a=diag[pair]
        cross=c[pair,0]*c[pair,1]
        gap=np.hypot(a[:,0]-a[:,1],2.*cross)
        top=.5*(a.sum(1)+gap)
        dr=rad_rate[pair]
        smallest=(dr[:,0]*a[:,1]+dr[:,1]*c[pair,0]**2)/top
        wlow=_weight(smallest,K,eps)
        whigh=_weight(top,K,eps)
        slope=np.divide(whigh-wlow,gap,out=np.zeros_like(gap),where=gap>0.)
        tang[pair,0,0]=wlow+slope*(a[:,0]-smallest)
        tang[pair,1,1]=wlow+slope*(a[:,1]-smallest)
        tang[pair,0,1]=tang[pair,1,0]=slope*cross
    tang*=sig[:,:,None]/sig[:,None,:]
    tang+=.5*eps*np.eye(2)
    tang*=amp[:,None,:]
    angular_div=(tang*(np.array([m,-1.])/r)[:,:,None]).sum(1)*psi.imag[:,None]
    v=1j*tang*psi.real[:,None,None]
    v[:,0,0]+=radial[:,0]*cut[:,0]
    v[:,1,1]+=radial[:,1]*cut[:,1]
    return v*unit[:,:,None],radial_div+angular_div

def contract(initial_qp,v,div):
    """Score adjustment for an admissible initial displacement field."""
    # x=(q-ip)/sqrt(2). A complex velocity maps to (sqrt(2)Re,-sqrt(2)Im).
    dq=initial_qp[:,0::2,None]
    dp=initial_qp[:,1::2,None]
    return -np.sqrt(2.)*np.sum(dq*v.real-dp*v.imag,axis=1)-div

@njit(inline="always")
def _advance(T,G,coef,j,C,FC,prior,post,qq):
    # F=[T 0; H I]. Save F C[:,0:4] and C_new[0:4,:].
    for r in range(4):
        z=coef[r//2,r%2,j]
        q=r-r%2
        for l in range(8):
            FC[r,l]=T[r,0]*C[0,l]+T[r,1]*C[1,l]+T[r,2]*C[2,l]+T[r,3]*C[3,l]
            FC[4+r,l]=C[4+r,l]+z*C[q,l]
    qq[0]=C[0,0]
    qq[1]=C[0,2]
    qq[2]=C[2,2]
    for r in range(8):
        for l in range(4):
            prior[r,l]=FC[r,l]
    for r in range(4):
        for l in range(r+1):
            v=T[r,0]*FC[l,0]+T[r,1]*FC[l,1]+T[r,2]*FC[l,2]+T[r,3]*FC[l,3]
            v+=G[r,0]*G[l,0]+G[r,1]*G[l,1]+G[r,2]*G[l,2]+G[r,3]*G[l,3]
            C[r,l]=C[l,r]=v
        for l in range(4,8):
            v=T[r,0]*FC[l,0]+T[r,1]*FC[l,1]+T[r,2]*FC[l,2]+T[r,3]*FC[l,3]
            C[r,l]=C[l,r]=v
    for r in range(4,8):
        z=coef[(r-4)//2,r%2,j]
        q=r-4-r%2
        for l in range(4,r+1):
            C[r,l]=C[l,r]=FC[l,r]+z*FC[l,q]
    for r in range(4):
        for l in range(8):
            post[r,l]=C[r,l]

@njit
def _measurement(N,E,D,inv,gain,sig,err,score):
    # Write lambda = N mu + E. E contains the gain-dependent future sources.
    for r in range(4):
        for l in range(4):
            v=0.
            for a in range(4):
                v-=N[l,a]*gain[a,r]
            N[4+r,l]=N[l,4+r]=v
        for k in range(2):
            v=0.
            for a in range(4):
                v-=gain[a,r]*E[k,a]
            E[k,4+r]=v
        v=0.
        for a in range(4):
            v-=gain[a,r]*D[a]
        D[4+r]=v
    for r in range(4):
        for l in range(r+1):
            v=inv[r,l]
            for a in range(4):
                v-=gain[a,r]*N[a,4+l]
            N[4+r,4+l]=N[4+l,4+r]=v
    for r in range(4):
        z=sig[r//2]*err[r//2,r%2]
        for l in range(8):D[l]+=N[l,4+r]*z
        for k in range(2):score[k]+=E[k,4+r]*z


@njit
def _reverse(T,G,prior,post,qq,N,E,D,NF,NG,frame,angles,xi,clock,share,m,th,a,b,kappa,wh,coef,j,
             score,jump,tmp,beta,shift,delta):
    # NF and NG differentiate the log-volume contribution against F and G.
    for r in range(8):
        for l in range(4):
            if r<4 or l%2==0:
                v=0.
                for p in range(8):v+=N[r,p]*prior[p,l]
                NF[r,l]=v
            if r<4 or l>=2:
                NG[r,l]=N[r,0]*G[0,l]+N[r,1]*G[1,l]+N[r,2]*G[2,l]+N[r,3]*G[3,l]
    c00,c02,c22=qq[0],qq[1],qq[2]
    for r in range(8):
        c00-=prior[r,0]*NF[r,0]
        c02-=prior[r,0]*NF[r,2]
        c22-=prior[r,2]*NF[r,2]
    f0,f1,p00,p02,p22,p000,p002,p022,p222=derivatives(frame[0],frame[1],m)
    # r0,r2 differentiate log-volume with respect to the two current q's.
    r0=r2=0.
    beta[0]=beta[1]=0.
    for l in range(2):
        u=2*l
        t=u+1
        ic=2 if share else 2+l
        co=angles[u]
        si=angles[t]
        U0=si*NF[u,0]+co*NF[t,0]
        U2=si*NF[u,2]+co*NF[t,2]
        sign=-a[l]*wh
        if l==0:
            delta[l]=sign*f0
            direct=p00*U0+p02*U2
            gu=p000*U0+p002*U2
            gv=p002*U0+p022*U2
            lap=p000*c00+2.*p002*c02+p022*c22
        else:
            delta[l]=sign*f1
            direct=p02*U0+p22*U2
            gu=p002*U0+p022*U2
            gv=p022*U0+p222*U2
            lap=p002*c00+2.*p022*c02+p222*c22
        score[l]-=sign*direct
        r0+=sign*th[l]*gu
        r2+=sign*th[l]*gv
        # s = derivative of G_clock through x_new. beta collects direct rotations.
        shift[u]=-kappa[l]*NG[t,ic]
        shift[t]=kappa[l]*NG[u,ic]
        da=b[l]*(co*NG[u,l]-si*NG[t,l])
        for r in range(4):
            da+=T[t,r]*NF[u,r]-T[u,r]*NF[t,r]
        beta[ic-2]+=kappa[l]*da
        # Conditional covariances for the curvature of the bounded force and clock.
        vc=1.
        for r in range(4):vc-=G[r,ic]*NG[r,ic]
        x0=G[u,ic]
        x1=G[t,ic]
        for r in range(8):
            x0-=post[u,r]*NG[r,ic]
            x1-=post[t,r]*NG[r,ic]
        c=sign*th[l]*lap
        u0=si*c+2.*kappa[l]*x1+kappa[l]**2*vc*frame[2+u]
        u1=co*c-2.*kappa[l]*x0+kappa[l]**2*vc*frame[2+t]
        jump[u]=G[u,l]*xi[l]-u0
        jump[t]=G[t,l]*xi[l]-u1
    for l in range(2):
        ic=2 if share else 2+l
        e=clock[ic-2]+beta[ic-2]
        jump[2*l]+=G[2*l,ic]*e
        jump[2*l+1]+=G[2*l+1,ic]*e
    for r in range(8):
        z=prior[r,0]*r0+prior[r,2]*r2
        z+=post[0,r]*shift[0]+post[1,r]*shift[1]+post[2,r]*shift[2]+post[3,r]*shift[3]
        if r<4:
            jump[r]+=z
            D[r]-=shift[r]
        else:jump[r]=z
    # The local score is lambda^T jump - r^T mu_old - s^T mu_new - d_theta.
    for r in range(8):
        v=0.
        for p in range(8):v+=N[r,p]*jump[p]
        D[r]+=v
    for l in range(2):
        u=2*l
        t=u+1
        co=angles[u]
        si=angles[t]
        v=delta[l]*(si*D[u]+co*D[t])
        for r in range(8):
            v+=E[l,r]*jump[r]
            E[l,r]+=delta[l]*(si*N[r,u]+co*N[r,t])
        score[l]+=v
        for r in range(4):
            w=T[0,r]*E[l,0]+T[1,r]*E[l,1]+T[2,r]*E[l,2]+T[3,r]*E[l,3]
            if r%2==0:
                w+=coef[r//2,0,j]*E[l,4+r]+coef[r//2,1,j]*E[l,5+r]
            tmp[r]=w
        for r in range(4):E[l,r]=tmp[r]
    _pull(T,coef,j,D,N,NF,tmp)
    D[0]-=r0
    D[2]-=r2

@njit
def _sweep(q,p,F,gamma,det,nu,sig,xi,clk,err,m,tau,theta,shared,coef):
    n,K=xi.shape[:2]
    steps=K*S
    h=tau/steps
    y=np.empty((n,K,2),np.complex128)
    raw=np.zeros((n,2))
    energy=np.zeros((n,2))
    peak=np.zeros(n)
    logs=np.zeros(n)
    minimum=np.zeros((n,2))
    initial=np.empty((n,4))
    Tstore=np.empty((steps,4,4))
    Gstore=np.empty((steps,4,4))
    prior=np.empty((steps,8,4))
    post=np.empty((steps,4,8))
    qq=np.empty((steps,3))
    saved=np.empty((steps,6))
    angles=np.empty((steps,4))
    inv=np.empty((K,4,4))
    gain=np.empty((K,4,4))
    C=np.empty((8,8))
    FC=np.empty((8,8))
    L=np.empty((4,4))
    LI=np.empty((4,4))
    x=np.empty(4)
    a=np.empty(2)
    b=np.empty(2)
    kappa=np.empty(2)
    omega=np.empty(2)
    N=np.empty((8,8))
    E=np.empty((2,8))
    D=np.empty(8)
    NG=np.empty((8,4))
    NF=np.empty((8,4))
    jump=np.empty(8)
    tmp=np.empty(4)
    beta=np.empty(2)
    shift=np.empty(4)
    delta=np.empty(2)
    zero=np.zeros(8)
    empty=np.zeros(4)
    for i in range(n):
        th=theta[i]
        share=shared[i]
        for l in range(2):
            x[2*l]=q[i,l]
            x[2*l+1]=p[i,l]
            a[l]=exp(-2.*gamma[i,l]*h)
            b[l]=sqrt(F[i,l]*(1.-a[l]*a[l]))
            if not b[l]>0.:raise ArithmeticError("Vanishing heat innovations")
            kappa[l]=sqrt(h)*nu[i,l]
            omega[l]=2.*pi*(m if l else 1.)/S+det[i,l]*h
        C.fill(0.)
        for k in range(K):
            for l in range(2):
                y[i,k,l]=sig[i,l]*complex(err[i,k,l,0],err[i,k,l,1])
            for j in range(S):
                it=k*S+j
                wh=.5*h if it==0 else h
                T=Tstore[it]
                G=Gstore[it]
                T.fill(0.)
                G.fill(0.)
                saved[it,0]=x[0]
                saved[it,1]=x[2]
                peak[i]=max(peak[i],abs(x[0]),abs(x[2]))
                f0,f1,d0,d1,d2,_,_,_,_=derivatives(x[0],x[2],m)
                for l in range(2):
                    u=2*l
                    w=u+1
                    force=f1 if l else f0
                    y[i,k,l]+=complex(coef[l,0,j],coef[l,1,j])*x[u]
                    angle=omega[l]+kappa[l]*clk[i,k,l,j]
                    co=cos(angle)
                    si=sin(angle)
                    angles[it,u]=co
                    angles[it,w]=si
                    rate=-wh*a[l]/b[l]
                    raw[i,l]+=rate*force*xi[i,k,l,j]
                    energy[i,l]+=(rate*force)**2
                    pp=a[l]*x[w]+b[l]*(xi[i,k,l,j]+th[l]*rate*force)
                    x[u],x[w]=co*x[u]+si*pp,co*pp-si*x[u]
                    saved[it,2+u]=x[u]
                    saved[it,2+w]=x[w]
                    if not np.isfinite(x[u]):raise ArithmeticError("Nonfinite trajectory")
                    j0=-a[l]*th[l]*wh*(d1 if l else d0)
                    j1=-a[l]*th[l]*wh*(d2 if l else d1)
                    T[u,0]=si*j0
                    T[w,0]=co*j0
                    T[u,2]=si*j1
                    T[w,2]=co*j1
                    T[u,u]+=co
                    T[w,u]-=si
                    T[u,w]=si*a[l]
                    T[w,w]=co*a[l]
                    G[u,l]=si*b[l]
                    G[w,l]=co*b[l]
                    ic=2 if share else 2+l
                    G[u,ic]=kappa[l]*x[w]
                    G[w,ic]=-kappa[l]*x[u]
                _advance(T,G,coef,j,C,FC,prior[it],post[it],qq[it])
            ld,_=_observe(C,zero,sig[i],inv[k],gain[k],empty,L,LI)
            logs[i]+=ld
        N.fill(0.)
        E.fill(0.)
        D.fill(0.)
        for k in range(K-1,-1,-1):
            _measurement(N,E,D,inv[k],gain[k],sig[i],err[i,k],minimum[i])
            for j in range(S-1,-1,-1):
                it=k*S+j
                wh=.5*h if it==0 else h
                _reverse(Tstore[it],Gstore[it],prior[it],post[it],qq[it],N,E,D,NF,NG,saved[it],angles[it],
                         xi[i,k,:,j],clk[i,k,:,j],share,m,th,a,b,kappa,wh,coef,j,minimum[i],jump,tmp,beta,shift,delta)
        for l in range(4):initial[i,l]=D[l]
    return y,minimum,initial,raw,energy,peak,logs


def labels(data,m,t,tau=TAU,*,shared=None,width=1.,scale=1.,details=False):
    """Return measurements and two n-by-2 physical scores.

    reduced shifts the hidden initial state and includes its exact divergence.
    minimum conditions on the hidden initial state. Multiplying the reduced
    score by a known-initial-state gate generally invalidates unbiasedness.
    """
    if len(data)!=10 or m not in (1,2,3) or not np.isfinite(tau) or tau<=0.:
        raise ValueError('Invalid model')
    n,K=data[7].shape[:2]
    if n<1 or K<1 or not (np.isfinite(width) and width>0. and np.isfinite(scale)):
        raise ValueError('Invalid batch, period count, width or scale')
    shapes=[(n,2)]*7+[(n,K,2,S)]*2+[(n,K,2,2)]
    if any(x.shape!=shape or not np.isfinite(x).all()for x,shape in zip(data,shapes)):
        raise ValueError('Invalid physical data')
    if any(np.min(data[j])<=0. for j in (2,3,6)):
        raise ValueError('Temperature, damping and sensor scales must be positive')
    theta=np.broadcast_to(np.asarray(t,dtype=float),(n,2)).copy()
    if not np.isfinite(theta).all():raise ValueError("Invalid gains")
    pairs=_flag(data,shared)
    v,div=initial_fields(data,m,tau,shared=pairs,width=width)
    y,minimum,init,raw,energy,peak,ld=_sweep(*data,m,tau,theta,pairs,quadrature(m))
    change=contract(init,v,div)
    out=dict(minimum=minimum,reduced=minimum+scale*change,path=raw,energy=energy,peak=peak)
    if details:
        out.update(initial_qp=init,field=v,div=div,change=change,logdet=ld)
    if not np.isfinite(y).all() or not all(np.isfinite(z).all()for z in out.values()):
        raise ArithmeticError("Nonfinite physical score")
    return y,out
