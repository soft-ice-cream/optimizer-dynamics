"""Compressed observation-adapted quadrature for the two-carrier model.

Given a front-end pilot, fit one or two thermal/sensor nodes per channel
and one or two shared speed nodes per record. For the single-slot rule the
two effective variances match posterior *precisions* at two frequencies.
The nuisance reference is a DCT approximation to the local experiment.
No latent training features or fitted calibration coefficients are used.

The relative masses undo the approximate reference likelihood at each node.
A common observation-dependent normalizing factor cancels in posterior odds.
Neither the fitted nodes nor their masses define a normalized density of Y.
"""
from common import np
from math import sqrt,log,exp,log1p
from functools import lru_cache
from period_core import njit
from posterior_gate import AMP
from mixture_limit import D0,V0,spectrum,thermal_nodes,legendre
from ends_audit_direct import LO,HI,clock_rule,sensor_rule
from ends_geo_spectral import _logint
from ends_geo_quadrature import _change

@njit
def _logcosh(x):
    z=abs(x)
    return z+log1p(exp(-2.*z))-log(2.)

@njit
def _add(a,b):
    return max(a,b)+log1p(exp(-abs(a-b)))

@njit
def _gam(D):
    a=max(.055,D/.75);b=min(.22,D/.18)
    t=(b-a)/a
    return a*t/log1p(t)if t>1.e-12 else a

@njit
def _norm(logq,w):
    peak=np.max(logq);v=0.
    for j in range(len(logq)):
        w[j]=exp(logq[j]-peak)
        v+=w[j]
    for j in range(len(logq)):w[j]/=v
    return peak+log(v)

@njit
def _twopoint(x,p):
    """Two-point Gaussian rule on a finite probability law."""
    mean=m2=m3=0.
    for j in range(len(x)):mean+=p[j]*x[j]
    for j in range(len(x)):
        t=x[j]-mean
        v=p[j]*t*t
        m2+=v;m3+=v*t
    if m2<1.e-24:return mean,mean,.5,.5
    h=m3/(2.*m2)
    t=sqrt(h*h+m2)
    u=max(np.min(x),mean+h-t)
    v=min(np.max(x),mean+h+t)
    if v-u<1.e-13:return mean,mean,.5,.5
    w=min(1.-1.e-14,max(1.e-14,(v-mean)/(v-u)))
    return u,v,w,1.-w

@njit
def _single(z,h,trend,w,r,k,D,s2,tangent,shift,binary):
    drift=-_gam(D)*r+.5*D/r
    speed=V0*(k*r)**2
    ell=g=H=0.
    for j in range(len(w)):
        a=s2+w[j]*D
        x=z[j].real-trend[j]*drift
        u=h[j].real*shift
        ell-=.5*(log(a)+x*x/a)
        g+=u*x/a;H+=u*u/a
        if tangent>0.:
            b=a+w[j]*speed
            y=z[j].imag
            v=h[j].imag*shift
            ell-=.5*tangent*(log(b)+y*y/b)
            g+=tangent*v*y/b;H+=tangent*v*v/b
    return ell+(_logcosh(g)-.5*H if binary else _logint(g,H,1.))

@njit
def _channel(z,h,trend,w,r,k,D,prior,s2,sprior,tangent,shift,binary,out,point,pivot,match):
    """Simultaneously form the reference law and a single effective state."""
    K=len(w)
    d=len(D);s=len(s2)
    a=np.empty((d,s));pr=np.empty((d,s))
    q=np.empty(d);p=np.empty(d)
    for j in range(d):
        for t in range(s):
            a[j,t]=sprior[t]+_single(z,h,trend,w,r,k,D[j],s2[t],tangent,shift,binary)
        q[j]=prior[j]+_norm(a[j],pr[j])
    _norm(q,p)
    x=w[0];y=w[min(pivot,K-1)]
    gx=gy=dr=md=mg=ms=pd=ps=0.
    for j in range(d):
        b=_gam(D[j])
        md+=p[j]*log(D[j]);mg+=p[j]*b
        force=-b*r+.5*D[j]/r
        for t in range(s):
            a0=p[j]*pr[j,t]
            inv=a0/(s2[t]+x*D[j])
            gx+=inv
            gy+=a0/(s2[t]+y*D[j])
            pd+=D[j]*inv/(s2[t]+y*D[j])
            ps+=s2[t]*inv/(s2[t]+y*D[j])
            dr+=force*inv
            ms+=a0*log(s2[t])
    if match:
        raw=pd/(gx*gy)
        d0=min(.75*.22,max(.18*.055,raw))
        s0=min(HI*HI,max(LO*LO,ps/(gx*gy)+y*(raw-d0)))
        g0=min(.22,d0/.18,max(.055,d0/.75,(.5*d0/r-dr/gx)/r))
    else:d0=exp(md);s0=exp(ms);g0=mg
    point[0]=d0;point[1]=g0;point[2]=s0
    if len(out)==1:
        for j in range(3):out[0,j]=point[j]
        out[0,3]=0.
        return
    left,right,w0,w1=_twopoint(np.log(D),p)
    for j in range(2):
        v=exp(left if not j else right)
        for t in range(s):
            a[j,t]=sprior[t]+_single(z,h,trend,w,r,k,v,s2[t],tangent,shift,binary)
        _norm(a[j],pr[j])
        g=0.
        for t in range(s):
            g+=pr[j,t]*(1./(s2[t]+x*v)if match else log(s2[t]))
        sig=min(HI*HI,max(LO*LO,1./g-x*v if match else exp(g)))
        l=_single(z,h,trend,w,r,k,v,sig,tangent,shift,binary)
        out[j,0]=v;out[j,1]=_gam(v);out[j,2]=sig
        out[j,3]=log(w0 if not j else w1)-l
    high=max(out[0,3],out[1,3])
    out[0,3]-=high;out[1,3]-=high

@njit
def _uniform2(g,b,H,C,J,nodes,weights):
    if abs(C)<1.e-11:return _logint(g,H,1.)+_logint(b,J,1.)
    peak=-1.e300
    for i in range(len(nodes)):
        u=nodes[i]
        val=weights[i]+u*(g-.5*u*H)+_logint(b-u*C,J,1.)
        peak=_add(peak,val)
    return peak

@njit
def _clock(z,h,trend,w,r,m,point,V,common,shift,binary,cut,nodes,weights):
    """Frozen angular evidence with a rank-one Gaussian detuning correction."""
    g=b=H=J=C=ell=0.
    delta=e0=e1=jj=0.
    r0=r[0];r1=r[1]
    for j in range(len(w)):
        x=z[j,0].imag;y=z[j,1].imag
        u=h[j,0].imag*shift;v=h[j,1].imag*shift
        a=point[0,2]+point[0,0]*w[j];c=point[1,2]+point[1,0]*w[j]
        k=w[j]*V
        A=a+k*r0*r0;B=c+k*m*m*r1*r1
        if common:
            det=a*c+k*(a*m*m*r1*r1+c*r0*r0)
            off=-k*m*r1*r0/det
        else:det=A*B;off=0.
        j0=B/det;j1=A/det
        z0=j0*x+off*y;z1=j1*y+off*x
        ell-=.5*(log(det)+z0*x+z1*y)
        g+=z0*u;b+=z1*v
        H+=u*u*j0;J+=v*v*j1;C+=u*v*off
        d=r1*trend[j]
        delta+=d*z1;e0+=u*d*off;e1+=v*d*j1;jj+=d*d*j1
        x=z[j,0].real-(-point[0,1]*r0+.5*point[0,0]/r0)*trend[j]
        y=z[j,1].real-(-point[1,1]*r1+.5*point[1,0]/r1)*trend[j]
        u=h[j,0].real*shift;v=h[j,1].real*shift
        g+=x*u/a;b+=y*v/c;H+=u*u/a;J+=v*v/c
    prior=cut*cut/3.
    f=prior/(1.+prior*jj)
    ell+=.5*(f*delta*delta-log1p(prior*jj))
    g-=f*e0*delta;b-=f*e1*delta
    H-=f*e0*e0;J-=f*e1*e1;C-=f*e0*e1
    if binary:return ell+_logcosh(g+b)-.5*(H+J+2.*C)
    return ell+_uniform2(g,b,H,C,J,nodes,weights)

@njit
def _speed(z,h,trend,w,r,m,point,V,vprior,shift,binary,cut,nodes,weights,velocity,mass,match):
    d=len(V)
    a=np.empty(d);p=np.empty(d)
    for j in range(d):
        e0=_clock(z,h,trend,w,r,m,point,V[j],False,shift,binary,cut,nodes,weights)
        e1=_clock(z,h,trend,w,r,m,point,V[j],True,shift,binary,cut,nodes,weights)
        a[j]=vprior[j]+_add(e0,e1)
    _norm(a,p)
    if len(velocity)==1:
        s0=point[0,0]+point[0,2]/w[0]
        s1=point[1,0]+point[1,2]/w[0]
        reg=sqrt(s0*s1)/(r[0]*r[1]*m)
        a0=a1=0.
        for j in range(d):
            a0+=p[j]*(1./(reg+V[j]) if match else log(V[j]))
            a1+=p[j]*V[j]/(reg+V[j])
        velocity[0]=min(1.75**2,max(.5**2,a1/a0 if match else exp(a0)))
        mass[0]=0.
        return
    l,u,p0,p1=_twopoint(np.log(V),p)
    for j in range(2):
        v=exp(l if not j else u)
        e0=_clock(z,h,trend,w,r,m,point,v,False,shift,binary,cut,nodes,weights)
        e1=_clock(z,h,trend,w,r,m,point,v,True,shift,binary,cut,nodes,weights)
        velocity[j]=v;mass[j]=log(p0 if not j else p1)-_add(e0,e1)
    high=max(mass[0],mass[1])
    mass[0]-=high;mass[1]-=high

@njit
def _fit(z,h,trend,w,r,m,D,prior,s2,sprior,V,vprior,nodes,weights,
         thermal,clock,tangent,shift,binary,cut,pivot,match):
    n=len(z)
    slot=np.empty((n,2,thermal,4))
    velocity=np.empty((n,clock));mass=np.empty_like(velocity)
    point=np.empty((2,3))
    for i in range(n):
        for l in range(2):
            _channel(z[i,:,l],h[i,:,l],trend,w,r[i,l],m if l else 1,D,prior,
                     s2[i,l],sprior[i,l],tangent,shift,binary,slot[i,l],point[l],pivot,match)
        _speed(z[i],h[i],trend,w,r[i],m,point,V,vprior,shift,binary,cut,nodes,weights,
               velocity[i],mass[i],match)
    return slot,velocity,mass

@lru_cache(None)
def _nodes(thermal,clock,order):
    d,p=thermal_nodes(thermal)
    v,w=clock_rule(clock)
    x,q=legendre(order,-1.,1.)
    return d,np.log(p),v,w,x,np.log(q)

def from_frame(z,h,r,trend,w,m,*,law='binary',thermal=1,clock=1,
               prior=4,sensor=8,velocity=5,order=4,tangent=.8,shift=1.,
               cut=1.3,pivot=2,match=True):
    """Return slot[n,2,M,4], squared speed[n,V], log mass[n,V].

    z and h are complex DCT observation and one-endpoint displacement.
    The slot in each channel stores D, gamma, sigma squared and log mass.
    Prior and velocity give the number of coarse screening nodes.
    Thermal and clock give the subsequent number of expensive nodes.
    """
    if (law not in ('binary','square') or m not in (1,2,3) or z.shape!=h.shape or
        z.ndim!=3 or z.shape[-1]!=2 or z.shape[1]<2 or
        not np.iscomplexobj(z)or not np.iscomplexobj(h)or
        r.shape!=(len(z),2) or trend.shape!=w.shape or w.shape!=(z.shape[1],)
        or thermal not in (1,2)or clock not in (1,2)or sensor<2 or
        prior<thermal or velocity<clock or order<2 or pivot<1 or
        min(tangent,shift,cut)<0. or np.any(w<=0.)):
        raise ValueError('Invalid observation frame or quadrature settings.')
    D,dp,V,vp,nodes,weights=_nodes(prior,velocity,order)
    rho=np.clip(r,.2,1.7)
    s2,sp=sensor_rule(z,rho,w,m,sensor)
    out=_fit(z,h,trend,w,rho,m,D,dp,s2,sp,V,vp,nodes,weights,thermal,clock,tangent,
             shift,law=='binary',cut,pivot,match)
    if not all(np.isfinite(q).all()for q in out):raise ArithmeticError('Invalid fitted nodes.')
    return out

def from_pilot(p,m,tau,*,amp=AMP,law='square',**options):
    """Compressed slots from ends_geo_model.chart. No operator labels."""
    z=p['z'];K=z.shape[1]+1
    h=_change(p,m,tau,amp)
    trend=tau*np.sqrt(K)*spectrum(K)[1]
    return from_frame(z,h,p['average'],trend,p['w'],m,law=law,**options)

def from_y(y,m,tau,*,amp=AMP,law='square',phase_passes=2,**options):
    import ends_geo_model as model
    p=model.chart(y,m,tau,phase_passes=phase_passes)
    return from_pilot(p,m,tau,amp=amp,law=law,**options)
