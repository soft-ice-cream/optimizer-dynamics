"""Marginalize random initial coordinates in stochastic-resonance supervision.

This estimator combines an analytic initial-state flux, an averaged open-loop
shift of the thermal and clock innovations, and one exact observation derivative.
Only the fixed initial condition, known teacher parameters and time scales are
used to choose the fields. No sensor realization enters a force coefficient.
"""
from common import *
from period_core import draws,S,TAU,njit,quadrature
from period_shift import mask
from period_bounded import derivatives
from math import sin,cos,sqrt,exp,pi
from functools import lru_cache
LO=np.sqrt(.45)
HI=np.sqrt(1.85)
def green(rate,K,eps):
    """Dirichlet inverse running sum. rate always has shape [n,2]."""
    d=2.*np.arcsinh(.5*np.sqrt(eps*rate))[:,None,:]
    j=np.arange(K)[None,:,None]
    f=np.expm1(-j*d)*np.expm1(-(K-j)*d)/(1.+np.exp(-K*d))
    return f/rate[:,None,:]
def anchor(rate,sigma,K,eps):
    """Sum of future whitened intercept weights, including first period."""
    d=2.*np.arcsinh(.5*np.sqrt(eps*rate))[:,None,:]
    j=np.arange(K)[None,:,None]
    prefix=np.exp(-(j+1)*d)*(-np.expm1(-2.*(K-j)*d))
    den=(-np.expm1(-d))*(1.+np.exp(-(2*K+1)*d))
    return prefix/(den*sigma[:,None,:]**2)
def radial_cut(r,q,scale=1.):
    h=np.sqrt(q)/scale
    a=np.exp(-(r-LO)*h);b=np.exp(-(HI-r)*h)
    return (1.-a)*(1.-b)/(1.+a*b),h*(a-b)/(1.+a*b)
def fields(data,m,tau,version='free',scale=1.):
    if m not in (1,2,3) or version not in ('free','half','sensor','fixed','none'):
        raise ValueError('Unknown field')
    q,p,F,gamma,det,nu,sig=data[:7]
    K=data[7].shape[1]
    if K<2 or tau<=0. or scale<=0.:raise ValueError('Bad time range')
    eps=tau/K
    x=(q-1j*p)/np.sqrt(2.)
    r=abs(x)
    if r.min()<LO-1.e-12 or r.max()>HI+1.e-12:
        raise ValueError('Initial prior outside the two standard annuli')
    unit=x/r
    psi=unit[:,1]*unit[:,0].conj()**m
    scaleR=2.**(-.5*(m+1))
    M=scaleR*np.column_stack([m*r[:,0]**(m-1)*r[:,1],r[:,0]**m])
    sign=np.array([[-1.,1.]])
    Rr=M*sign*psi.imag[:,None]
    Rt=M*psi.real[:,None]
    R=(Rr+1j*Rt)*unit
    heat=gamma*F
    if version=='none':
        return dict(R=R,v=x*0.,div=np.zeros(len(x)),g=np.zeros((len(x),K,2),complex))
    # The Cartesian frame rotates with each initial phase. In this frame
    # the radial covariance is diagonal. The tangential part can be coupled.
    rate=heat/sig**2
    t=r*nu/sig
    mat=(t[:,:,None]*t[:,None,:])*(np.eye(2)+(1.-np.eye(2))*mask(data)[:,None,None])
    mat[:,np.arange(2),np.arange(2)]+=rate
    eig,U=np.linalg.eigh(mat)
    f=green(rate,K,eps)
    e=green(eig,K,eps)
    gR=f*Rr[:,None,:]/sig[:,None,:]**2
    vec=np.einsum('nij,ni->nj',U,M/sig)
    tang=np.einsum('nij,nkj->nki',U,e*vec[:,None,:])/sig[:,None,:]
    gT=tang*psi.real[:,None,None]
    # t_1=eps/2. At the first point the optimal score is -g_1.
    av=.5*eps+f[:,1]
    bt=.5*eps*M+sig**2*tang[:,1]
    anc=anchor(rate,sig,K,eps)
    if version=='half':
        av=np.full_like(av,tau*.5)
        bt=M*(tau*.5)
    cut,jac=radial_cut(r,anc[:,0],scale)
    vr=av*Rr*cut
    vt=bt*psi.real[:,None]
    v=(vr+1j*vt)*unit
    # Exact polar divergence of the initial control in Lebesgue coordinates.
    # An angular component's radial derivative is absent from the trace.
    ang=np.array([[m,-1.]])
    div=((sign*M*av*(jac+cut*np.array([[m,1.]])/r)+ang*bt/r).sum(1)*psi.imag)
    shift=av*Rr*(1.-cut)
    if version=='fixed':
        v=v*0.;div=div*0.
        shift=av*Rr
        # For the known-intercept variant both tangential and radial
        # directions need the initial response adjustment.
        G=anchor(eig,np.ones_like(eig),K,eps)
        z=np.einsum('nij,ni->nj',U,vt/sig)
        gT+=np.einsum('nij,nkj->nki',U,G*z[:,None,:])/sig[:,None,:]
    gR+=anc*shift[:,None,:]
    g=(gR+1j*gT)*unit[:,None,:]
    if version in ('half','sensor'):g*=0.
    return dict(v=v,div=div,g=g,R=R)
@lru_cache(None)
def carriers(m):
    idx=np.arange(S)[None,:]*np.array([[1.],[m]])
    # A positive unit thermal impulse rotates by -omega*j from the kick
    # to the next nominal cycle. Store its Cartesian quadrature directions.
    return np.ascontiguousarray(-1j*np.exp(-2j*np.pi*idx/S))
@njit
def _run(q0,p0,F,gam,det,nu,sig,xi,clock,err,m,tau,theta,coef,P,v,div,g,both,R):
    n,K=xi.shape[:2]
    h=tau/(K*S);root=sqrt(h)
    res=np.zeros((n,8))
    y=np.zeros((n,K,2),np.complex128)
    x=np.empty(2);p=np.empty(2);dx=np.empty(2);dp=np.empty(2)
    a=np.empty(2);b=np.empty(2);w=np.empty(2);qinit=np.empty(2,np.complex128)
    for i in range(n):
        for l in range(2):
            x[l]=q0[i,l];p[l]=p0[i,l]
            qinit[l]=complex(x[l],-p[l])/sqrt(2.)
            dx[l]=-sqrt(2.)*v[i,l].real;dp[l]=sqrt(2.)*v[i,l].imag
            a[l]=exp(-2*gam[i,l]*h)
            b[l]=sqrt(F[i,l]*(1.-a[l]*a[l]))
        ez=0.;cz=0.;sz=0.;norm=0.;linear=0.;offset=0.
        for k in range(K):
            for l in range(2):
                w[l]=root*nu[i,l]*(qinit[l].conjugate()*g[i,k,l]).imag
            if both[i]:
                w[0]+=w[1]
                w[1]=w[0]
            dz=np.zeros(2,np.complex128)
            for j in range(S):
                d=derivatives(x[0],x[1],m)
                step=h*(.5 if j==0 and k==0 else 1.)
                t0=dx[0];t1=dx[1]
                for l in range(2):
                    c=complex(coef[l,0,j],coef[l,1,j])
                    y[i,k,l]+=c*x[l]
                    dz[l]+=c*dx[l]
                    heat=root*sqrt(2.*gam[i,l]*F[i,l])*(g[i,k,l].conjugate()*P[l,j]).real
                    ez+=xi[i,k,l,j]*heat
                    if l==0 or not both[i]:cz+=clock[i,k,l,j]*w[l]
                    pm=a[l]*(p[l]-theta[i]*step*d[l])+b[l]*xi[i,k,l,j]
                    fd=d[2+l]*t0+d[3+l]*t1
                    dpm=a[l]*(dp[l]-step*(d[l]+theta[i]*fd))-b[l]*heat
                    ang=2*pi*(1 if l==0 else m)/S+h*det[i,l]+root*nu[i,l]*clock[i,k,l,j]
                    c=cos(ang);s=sin(ang)
                    x[l],p[l]=c*x[l]+s*pm,-s*x[l]+c*pm
                    da=-root*nu[i,l]*w[l]
                    dx[l],dp[l]=c*dx[l]+s*dpm+da*p[l],-s*dx[l]+c*dpm-da*x[l]
            for l in range(2):
                z=complex(err[i,k,l,0],err[i,k,l,1])
                y[i,k,l]+=sig[i,l]*z
                sz+=(z.conjugate()*dz[l]).real/sig[i,l]
                norm+=abs(dz[l]/sig[i,l])**2
                right=g[i,k+1,l] if k+1<K else 0j
                adj=g[i,k,l]-right
                linear+=(z.conjugate()*adj).real*sig[i,l]
                offset+=((y[i,k,l]-qinit[l]).conjugate()*adj).real
        res[i,0]=-div[i]+ez+cz+sz
        res[i,1]=-div[i];res[i,2]=ez;res[i,3]=cz;res[i,4]=sz
        res[i,5]=norm;res[i,6]=-div[i]+ez+cz+linear;res[i,7]=offset-div[i]
    return y,res
def labels(data,m,theta,tau=TAU,version='free',scale=1.,details=False):
    t=np.broadcast_to(theta,(len(data[0]),)).copy().astype(float)
    f=fields(data,m,tau,version,scale)
    y,a=_run(*data,m,tau,t,quadrature(m),carriers(m),f['v'],f['div'],f['g'],mask(data),f['R'])
    if not np.isfinite(y).all() or not np.isfinite(a).all():raise ArithmeticError('Unstable origin change')
    return y,(a if details else a[:,0])
