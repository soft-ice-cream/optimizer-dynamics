"""Causal resonant change of measure. No differentiation through the simulator.

Each noise block is translated on the basis of both past paths only. The
shift uses the solution of a frozen finite-window problem with period averaging.
"""
from ends_transport import *
from scipy.special import expit
from functools import lru_cache
from math import exp,asinh,expm1
@lru_cache(None)
def fractions(m,kind):
    j=np.arange(S)
    w=np.zeros((2,S),complex)
    c=np.zeros(S)
    if kind=='exact':
        for i in j:
            f=(j>i)&(j%2==0)
            c[i]=np.sum(f)/(S/2.)
            for l,k in enumerate((1,m)):
                w[l,i]=(np.exp(-4j*np.pi*k*j[f]/S)).sum()/(S/2.)
    elif kind=='average':c=1.-(j+.5)/S
    elif kind=='end':c[:]=1.
    else:raise KeyError(kind)
    return c,w

@njit
def green_pair(mu,n,d,r):
    """First two tail sums of p=(I+mu W)^-1[d+(j+1/2)r] in O(log n)."""
    a=1.-mu/6.
    b=1.+mu/3.
    h=sqrt(mu*(1.+mu/12.))
    w=a/(b+h)
    # avoid small-mu arithmetic at the constant zero process-noise limit
    if mu==0.:
        g=n*d+.5*n*n*r
        return g,g-d-.5*r
    if mu<1.e-4:
        z=-2.*asinh(.5*sqrt(mu/a))
        L=expm1(z)*expm1(z*(n-1))/(1.+exp(z*n))*(r/mu)
        H=w*expm1(2.*z*(n-1))/expm1(2.*z*n)
    else:
        u=w**(n-1)
        v=u*w
        L=(1.-w)*(1.-u)/(1.+v)*(r/mu)
        H=w*(1.-u*u)/(1.-v*v)
    p=(d+.5*r+a*L)/(b-a*H)
    return p,H*p+L

@njit
def green_matrix(a,b,c,n,d0,d1,r0,r1):
    """Independent radial directions or the two modes of the clock covariance."""
    if abs(c)<1.e-30:
        u0,w0=green_pair(a,n,d0,r0)
        u1,w1=green_pair(b,n,d1,r1)
    else:
        z=.5*(b-a)
        h=sqrt(z*z+c*c)
        largest=.5*(a+b)+h
        smallest=max(0.,(a*b-c*c)/largest)
        # Orthogonal projection onto the fast diffusion eigenmode.
        d=.5*(1.-z/h)
        e=.5*c/h
        dp=d*d0+e*d1
        dq=e*d0+(1.-d)*d1
        rp=d*r0+e*r1
        rq=e*r0+(1.-d)*r1
        x,y=green_pair(largest,n,dp,rp)
        u,w=green_pair(smallest,n,d0-dp,r0-rp)
        u0=x+u;w0=y+w
        x,y=green_pair(largest,n,dq,rq)
        u,w=green_pair(smallest,n,d1-dq,r1-rq)
        u1=x+u;w1=y+w
    return u0,u1,w0,w1

@njit
def forces(x,y,m,P):
    if max(abs(x),abs(y))<=2.*sqrt(2.):
        a=1j*2.**(-.5*(m+1))
        return a*m*x.conjugate()**(m-1)*y,a*x**m
    u=0j;v=0j
    for j in range(S):
        q=sqrt(2.)*(1j*P[0,j]*x.conjugate()).real
        r=sqrt(2.)*(1j*P[1,j]*y.conjugate()).real
        f=derivatives(q,r,m)
        u-=P[0,j]*f[0]/(S*sqrt(2.))
        v-=P[1,j]*f[1]/(S*sqrt(2.))
    return u,v

@njit
def gradient(x,d,n,m,eps,heat,nu,sig,both,P,left,right,unit,rho,clock,dp,dr,tgt1,tgt2,
             use_force,use_thermal,use_clock):
    z,w=forces(x[0],x[1],m,P)
    for l in range(2):
        a=abs(x[l])
        unit[l]=x[l]/max(a,1.e-14) if a>1.e-14 else 1.+0j
        rho[l]=eps*heat[l]/sig[l]**2 if use_thermal else 0.
        clock[l]=sqrt(eps)*a*nu[l]/sig[l] if use_clock else 0.
        dp[l]=d[l]*unit[l].conjugate()/sig[l]
        dr[l]=(z if l==0 else w)*unit[l].conjugate()*eps/sig[l] if use_force else 0j
        u,v=green_pair(rho[l],n,dp[l].real,dr[l].real)
        left[l]=u
        right[l]=v
    cross=clock[0]*clock[1] if both else 0.
    a,b,c,e=green_matrix(rho[0]+clock[0]**2,rho[1]+clock[1]**2,cross,
              n,dp[0].imag,dp[1].imag,dr[0].imag,dr[1].imag)
    left[0]+=1j*a;left[1]+=1j*b
    right[0]+=1j*c;right[1]+=1j*e
    for l in range(2):
        tgt1[l]=left[l]*unit[l]/sig[l]
        tgt2[l]=right[l]*unit[l]/sig[l]

@njit
def _both(xp,xn,theta,temp,damper,det,nu,sig,xi,clk,share,m,tau,amp,Q,P,frac,alt,
          strength,force,thermal,angular,replay,history,history_v,cap):
    n,K=xi.shape[:2]
    out=np.zeros((n,K,2,2),np.complex128)
    extra=np.zeros((n,6))
    q=np.empty((2,2));p=np.empty((2,2))
    X=np.empty(2,np.complex128);d=np.empty_like(X)
    unit=np.empty_like(X);dp=np.empty_like(X);dr=np.empty_like(X)
    lft=np.empty_like(X);rgt=np.empty_like(X);G0=np.empty_like(X);G1=np.empty_like(X)
    g=np.empty(2);b=np.empty(2);heat=np.empty(2);rho=np.empty(2)
    scale=np.empty(2);clock=np.empty(2);v=np.empty(2);z=np.empty(2)
    U=np.empty((S,2));V=np.empty((S,2))
    eps=tau/K;h=eps/S;root=sqrt(h)
    for i in range(n):
        s=theta[i]
        for l in range(2):
            g[l]=exp(-2.*damper[i,l]*h)
            b[l]=sqrt(temp[i,l]*(1.-g[l]*g[l]))
            heat[l]=damper[i,l]*temp[i,l]
            scale[l]=sqrt(2.*heat[l]*h)
            q[0,l]=xp[i,l].real*sqrt(2.)
            p[0,l]=-xp[i,l].imag*sqrt(2.)
            q[1,l]=xn[i,l].real*sqrt(2.)
            p[1,l]=-xn[i,l].imag*sqrt(2.)
        accum=0.;energy=0.;divergence=0.;peak=0.
        for k in range(K):
            for l in range(2):
                first=complex(q[0,l],-p[0,l])/sqrt(2.)
                second=complex(q[1,l],-p[1,l])/sqrt(2.)
                X[l]=.5*(first+second)
                d[l]=.5*(first-second)/amp
                peak=max(peak,abs(d[l]))
                divergence+=abs(d[l]/sig[i,l])**2
            gradient(X,d,K-k,m,eps,heat,nu[i],sig[i],share[i],P,lft,rgt,unit,rho,
                  clock,dp,dr,G0,G1,force,thermal,angular)
            shift_norm=0.
            for j in range(S):
                for l in range(2):
                    delta=G0[l]-G1[l]
                    G=strength*(G1[l]+frac[j]*delta+alt[l,j]*delta.conjugate())
                    z[l]=scale[l]*(G.conjugate()*P[l,j]).real if thermal else 0.
                    v[l]=root*nu[i,l]*(X[l].conjugate()*G).imag if angular else 0.
                if share[i]:
                    v[0]+=v[1]
                    v[1]=v[0]
                for l in range(2):
                    U[j,l]=z[l];V[j,l]=v[l]
                    shift_norm+=z[l]**2
                    if l==0 or not share[i]:shift_norm+=v[l]**2
            # The limiter only sees past periods and preserves the unit
            # diagonal of the innovation Jacobian, including on saturation.
            radius=amp*sqrt(shift_norm)
            extra[i,4]=max(extra[i,4],radius)
            shrink=1.
            if radius>cap and cap>0.:
                shrink=cap/radius
                extra[i,5]+=1.
            for j in range(S):
                for l in range(2):
                    z[l]=shrink*U[j,l];v[l]=shrink*V[j,l]
                for l in range(2):
                    if replay:
                        history[i,k,l,j]=z[l]
                        history_v[i,k,l,j]=v[l]
                    accum+=xi[i,k,l,j]*z[l]
                    energy+=z[l]*z[l]
                    if l==0 or not share[i]:
                        accum+=clk[i,k,l,j]*v[l]
                        energy+=v[l]*v[l]
                for bnd in range(2):
                    a=amp if bnd==0 else -amp
                    offset=(s-a)
                    F=derivatives(q[bnd,0],q[bnd,1],m)
                    for l in range(2):
                        out[i,k,bnd,l]+=complex(Q[l,0,j],Q[l,1,j])*q[bnd,l]
                        xi_t=xi[i,k,l,j]+offset*z[l]
                        clk_t=clk[i,k,l,j]+offset*v[l]
                        pm=g[l]*(p[bnd,l]-a*h*(.5 if k==j==0 else 1.)*F[l])+b[l]*xi_t
                        ang=2.*pi*(1 if l==0 else m)/S+h*det[i,l]+root*nu[i,l]*clk_t
                        co=cos(ang);si=sin(ang)
                        old=q[bnd,l]
                        q[bnd,l]=co*old+si*pm
                        p[bnd,l]=co*pm-si*old
        extra[i,0]=amp*(accum+s*energy)
        extra[i,1]=energy
        extra[i,2]=divergence
        extra[i,3]=peak
    return out,extra

def bundle(d,m,tau,rng,amp=AMP,mode='free',width=1.,strength=1.,force=True,
           thermal=True,angular=True,kind='exact',details=False,cap=0.):
    if amp<=0. or tau<=0. or m not in (1,2,3):raise ValueError('bad experiment')
    a=prep(d,m,tau,mode,width)
    xp,jp=initial(a,amp)
    xn,jn=initial(a,-amp)
    M=.5*(np.exp(jp)+np.exp(jn))
    p=np.exp(jp)/(2.*M)
    s=np.where(rng.random(len(p))<p,1.,-1.)
    t=s*amp
    h=lambda:np.empty_like(d[7])if details else np.zeros((1,1,1,1))
    u,v=h(),h()
    f,b=_both(xp,xn,t,*d[2:9],mask(d),m,tau,amp,quadrature(m),ori.carriers(m),
        *fractions(m,kind),float(strength),force,thermal,angular,details,u,v,float(cap))
    h0=.5*(jp-jn)
    h1=b[:,0]
    noise=d[9][...,0]+1j*d[9][...,1]
    diff=(f[:,:,0,:]-f[:,:,1,:])/d[6][:,None,:]
    h2=.5*np.sum((noise.conj()*diff).real,axis=(1,2))
    e=.25*np.sum(abs(diff)**2,axis=(1,2))
    sign=h0+h1
    positive=expit(2.*sign)
    plus=np.tanh(sign+h2+e)
    minus=np.tanh(sign+h2-e)
    S=d[6][:,None,:]*noise
    x=dict(p=f[:,:,0,:]+S,a=f[:,:,1,:]+S,w=positive,wneg=expit(-2.*sign),M=M,s=s,Tp=plus,Ta=minus,
              info=b,shift=e,hprior=h0)
    if details:x.update(xp=xp,xn=xn,jp=jp,jn=jn,heat=u,clk=v,field=a)
    if not np.isfinite([M,positive,plus,minus,e]).all()or np.min(M)<=0.:raise ArithmeticError('invalid ratio')
    return x

def draw(b):
    return (np.where(b['s'][:,None,None]>0.,b['p'],b['a']),b['M'],
        np.where(b['s']>0.,b['Tp'],b['Ta']))
def pair(b,blend=1.):
    """Both observations for the same sampled mixture chart. blend=0 gives hard targets."""
    M,w=b['M'],b['w']
    p=2.*M*w;a=2.*M*b.get('wneg',1.-w)
    return (np.concatenate([b['p'],b['a']]),np.r_[p,a],
      np.r_[blend*b['Tp']+(1.-blend),blend*b['Ta']-(1.-blend)])
