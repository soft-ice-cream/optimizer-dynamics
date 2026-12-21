"""Separate the period average of the true slow variables from the demodulator.

The sensor readout and the latent period mean respond to the *same* heat
and clock shocks with different impulse kernels. Their difference is used
inside the drift linearization, never supplied by the physical simulator.
"""
from common import np
from math import log,exp,cos,sin,sqrt,erfc,pi
from period_core import njit,S
from posterior_gate import AMP
from ends_geo_block import factor,_sumexp
from ends_geo_linear import _det4,_gradient
from ends_audit_direct import clock_rule,_mass,INNER,OUTER
from mixture_limit import legendre
import ends_geo_model as model
import ends_geo_quadrature as quad

@njit
def _cross(r,phase,carrier,m,eps):
    """Return DH, DU, DD for D=readout minus trapezoidal slow average."""
    n,K=r.shape[:2]
    out=np.zeros((n,K,3,4,4,2))
    Z=np.empty((2,3,4,S))
    for i in range(n):
        for k in range(K):
            for j in range(2):
                a=r[i,k,j];phi=phase[i,k,j];u=complex(cos(phi),sin(phi))
                nu=1. if j==0 else float(m)
                for s in range(S):
                    for src in range(2):
                        if src==0:
                            h=carrier[0,j,s]*u.conjugate()
                            b=carrier[1,j,s]*u.conjugate()
                        else:
                            h=nu*a*(u.real*carrier[2,j,s]+u.imag*carrier[3,j,s])*u.conjugate()
                            b=1j*nu*a/sqrt(S)
                        w=1.-(s+.5)/S
                        d=h-w*b
                        Z[src,0,2*j,s]=h.real
                        Z[src,0,2*j+1,s]=h.imag/a
                        Z[src,1,2*j,s]=(b-h).real
                        Z[src,1,2*j+1,s]=(b-h).imag/a
                        Z[src,2,2*j,s]=d.real
                        Z[src,2,2*j+1,s]=d.imag/a
            for src in range(2):
                for j in range(4):
                    for l in range(4):
                        if src==0 and j//2!=l//2:continue
                        for z in range(3):
                            x=0.
                            for s in range(S):x+=Z[src,2,j,s]*Z[src,z,l,s]
                            out[i,k,z,j,l,src]=eps*x
    return out

def _bias(pilot,m,tau,amp):
    _,drv,move=model.geometry(pilot,m,tau,amp=amp)
    h=tau/pilot['obs'].shape[1]
    d=np.empty((*drv.shape[:-1],5))
    d[...,:4]=drv
    d[:,:,::2,0]+=.5*h*pilot['r']
    d[:,:,::2,1]-=.25*h/pilot['r']
    d[...,4]=move[:,:,0]-.5*move[:,:,1]
    return d

def gradient(pilot,m,tau,amp=AMP,step=1.e-5):
    """Central difference of the non-averaged part of the readout mean."""
    n,K=pilot['obs'].shape[:2]
    out=np.empty((n,K,4,4,5))
    for j in range(4):
        key='phase' if j%2 else 'r'
        v=np.zeros_like(pilot[key]);v[:,:,j//2]=step
        up=_bias(dict(pilot,**{key:pilot[key]+v}),m,tau,amp)
        down=_bias(dict(pilot,**{key:pilot[key]-v}),m,tau,amp)
        out[:,:,:,j]=(up-down)/(2.*step)
    return out

@njit
def _inverse(A,inv):
    """Small dense inverse with partial pivoting, overwriting A."""
    for j in range(4):
        for l in range(4):inv[j,l]=1. if j==l else 0.
    for j in range(4):
        p=j
        for l in range(j+1,4):
            if abs(A[l,j])>abs(A[p,j]):p=l
        if p!=j:
            for l in range(4):
                A[p,l],A[j,l]=A[j,l],A[p,l]
                inv[p,l],inv[j,l]=inv[j,l],inv[p,l]
        d=A[j,j]
        if abs(d)<1.e-10:raise ArithmeticError('Singular readout map.')
        for l in range(4):
            A[j,l]/=d
            inv[j,l]/=d
        for p in range(4):
            if p==j:continue
            d=A[p,j]
            for l in range(4):
                A[p,l]-=d*A[j,l]
                inv[p,l]-=d*inv[j,l]

@njit
def _hermite(x,s):
    l=(INNER-x)/s;u=(OUTER-x)/s
    if l>=0.:P=.5*(erfc(l/sqrt(2.))-erfc(u/sqrt(2.)))
    else:P=.5*(erfc(-u/sqrt(2.))-erfc(-l/sqrt(2.)))
    a=exp(-.5*l*l)/sqrt(2.*pi);b=exp(-.5*u*u)/sqrt(2.*pi)
    den=max(1.e-300,x*P+s*(a-b))
    c1=(s*P+INNER*a-OUTER*b)/den
    c2=((INNER*l+s)*a-(OUTER*u+s)*b)/den
    c3=((INNER*(l*l-1.)+s*l)*a-(OUTER*(u*u-1.)+s*u)*b)/den
    return log(den),c1,c2,c3

@njit
def _pair(x,u,y,v,rho):
    l,a,b,c=_hermite(x,u);h,d,e,f=_hermite(y,v)
    corr=1.+rho*(a*d+rho*(.5*b*e+rho*c*f/6.))
    # Near-impossible one-channel observations are not approximated by a
    # negative truncated Hermite mass. Fall back to the product there.
    return l+h+(log(corr)if corr>0. else 0.)

@njit
def _compose(L,A,T,C):
    # C = L A L^T recorded as HH, UU, UH blocks.
    for j in range(8):
        for l in range(12):T[j,l]=0.
        for p in range(12):
            x=L[j,p]
            for l in range(12):T[j,l]+=x*A[p,l]
    for j in range(8):
        for p in range(j+1):
            x=0.
            for l in range(12):x+=T[j,l]*L[p,l]
            if j<4:C[0,j,p]=x;C[0,p,j]=x
            elif p<4:C[2,j-4,p]=x
            else:C[1,j-4,p-4]=x;C[1,p-4,j-4]=x

@njit
def _likelihood(obs,phase,r,mom,drv,moves,cross,grad,alias,slot,velo,mass,deltas,weight,
                tau,m,motion,slope,transport,shared_extra,joint,atten,bridge):
    n,K=obs.shape[:2]
    M=slot.shape[2];eps=tau/K
    out=np.empty((n,2))
    W=np.empty((2,len(velo)*2*M*M))
    points=np.empty(len(deltas))
    state=np.empty((2,4));C=np.empty((K,3,4,4));mean=np.empty((K,2,4))
    off=np.zeros((K,4,4));center=np.empty((2,3))
    J=np.empty((4,4));D=np.empty((4,4));E=np.empty((4,4));I=np.empty((4,4))
    R=np.empty((4,4));P=np.empty((4,4));L=np.empty((8,12));A=np.empty((12,12))
    T=np.empty((8,12));d=np.empty(4);dd=np.empty(4);step=np.empty(4)
    for i in range(n):
        cursor=0
        for t in range(len(velo)):
            speed=velo[t]
            for p in range(M):
                for q in range(M):
                    for l in range(4):
                        state[0,l]=slot[i,0,p,l]
                        state[1,l]=slot[i,1,q,l]
                    prior=state[0,3]+state[1,3]+mass[t]-log(2.)
                    for shared in range(2):
                        for side in range(2):
                            sign=1.-2.*side
                            volume=0.
                            for k in range(K):
                                nu=state[0,0]*(m/r[i,k,0])**2+state[1,0]/r[i,k,1]**2
                                if not shared:nu+=2.*m*m*speed
                                f=sign*exp(-atten*eps*nu/12.)
                                for a in range(4):
                                    c=a//2
                                    rho=r[i,k,c];sig=state[c,2];g=state[c,1];h=state[c,0]
                                    y=drv[i,k,a,0]*g+drv[i,k,a,1]*h+drv[i,k,a,2]*speed+drv[i,k,a,3]*sig
                                    b=eps*(-g*rho+.5*h/rho)if a%2==0 else 0.
                                    H=y+f*moves[i,k,0,a];B=b+f*moves[i,k,1,a]
                                    Hd=moves[i,k,2,a];Bd=moves[i,k,3,a]
                                    mean[k,0,a]=H;step[a]=B
                                    off[k,2,a]=Hd;off[k,3,a]=Bd
                                    d[a]=obs[i,k,a]-(phase[i,k,c]if a%2 else rho)-motion*(H-.5*B)
                                    dd[a]=-motion*(Hd-.5*Bd)
                                    for b in range(4):
                                        v=1. if a==b else 0.
                                        j=f*grad[i,k,a,b]
                                        if a==b and a%2==0:j-=eps*(g+.5*h/rho**2)
                                        J[a,b]=j
                                        v0=alias[i,k,a,b]
                                        z=slope*(g*v0[0]+h*v0[1]+speed*v0[2]+sig*v0[3]+f*v0[4])
                                        E[a,b]=z
                                        D[a,b]=v+z
                                        heat=h if c==b//2 else 0.
                                        clock=speed if shared or c==b//2 else 0.
                                        sensor=0.
                                        if a==b:sensor=sig/(rho*rho) if a%2 else sig
                                        extra=0.
                                        if a%2==0 and b%2==0:
                                            coeff=(1. if c==0 else m*m)*(1. if b==0 else m*m)
                                            beta=1. if a==b else shared_extra*shared
                                            extra=beta*coeff*(eps*speed)**2*rho*r[i,k,b//2]/180.
                                        A[a,b]=heat*mom[i,k,0,a,b,0]+clock*mom[i,k,0,a,b,1]+sensor+extra
                                        A[4+a,4+b]=heat*mom[i,k,1,a,b,0]+clock*mom[i,k,1,a,b,1]+sensor+extra
                                        A[4+a,b]=heat*mom[i,k,2,a,b,0]+clock*mom[i,k,2,a,b,1]-sensor-extra
                                        A[b,4+a]=A[4+a,b]
                                        for u in range(3):
                                            v=heat*cross[i,k,u,a,b,0]+clock*cross[i,k,u,a,b,1]
                                            z=transport*transport if u==2 else transport
                                            v=v*z+(extra*z+sensor)*(-1. if u==1 else 1.)
                                            A[8+a,4*u+b]=v
                                            if u<2:A[4*u+b,8+a]=v
                                _inverse(D,I)
                                for a in range(4):
                                    for b in range(4):
                                        s=0.;u=0.
                                        for j in range(4):
                                            s+=J[a,j]*I[j,b]
                                            u+=(.5*J[a,j]+E[a,j])*I[j,b]
                                        R[a,b]=u;P[a,b]=s
                                        v=1. if a==b else 0.
                                        D[a,b]=v-u
                                        z=bridge*J[a,b]/12.
                                        L[a,b]=v-z;L[a,4+b]=-z;L[a,8+b]=-u
                                        L[4+a,b]=z;L[4+a,4+b]=v+z;L[4+a,8+b]=u-s
                                volume+=log(max(abs(_det4(D)),1.e-14))
                                for a in range(4):
                                    x=step[a];v=mean[k,0,a]
                                    y=off[k,3,a];w=off[k,2,a]
                                    for j in range(4):
                                        z=bridge*J[a,j]/12.
                                        x+=P[a,j]*d[j]
                                        v+=R[a,j]*d[j]-z*step[j]
                                        y+=P[a,j]*dd[j]
                                        w+=R[a,j]*dd[j]-z*moves[i,k,3,j]
                                    mean[k,1,a]=x;mean[k,0,a]=v
                                    off[k,3,a]=y;off[k,2,a]=w
                                _compose(L,A,T,C[k])
                            G,ell=factor(C,obs[i],mean,off,r[i])
                            for j in range(2):
                                a=2*j;v=C[0,0,a,a]-G[3+j,3+j]
                                if v<=0.:raise ArithmeticError('Invalid initial covariance.')
                                center[j,0]=obs[i,0,a]-mean[0,0,a]-G[0,3+j]
                                center[j,1]=off[0,2,a]-G[2,3+j]
                                center[j,2]=sqrt(v)
                            a=center[0,2];b=center[1,2]
                            rho=(C[0,0,0,2]-G[3,4])/(a*b)
                            if abs(rho)>=1.:raise ArithmeticError('Nonpositive radial prior covariance.')
                            for l in range(len(deltas)):
                                delta=deltas[l]
                                val=weight[l]+delta*(G[0,2]-.5*delta*G[2,2])
                                x=center[0,0]-delta*center[0,1]
                                y=center[1,0]-delta*center[1,1]
                                if joint:val+=_pair(x,a,y,b,rho)
                                else:val+=_mass(x,a,True)+_mass(y,b,True)
                                points[l]=val
                            W[side,cursor]=prior+volume-.5*(ell+G[0,0])+_sumexp(points)
                        cursor+=1
        for side in range(2):out[i,side]=_sumexp(W[side])
    return out

def build(y,m,tau,*,amp=AMP,radial='smooth',phase='filter',need_gradient=True,
          thermal=2,prior_order=7,sensor=1,**options):
    p=model.chart(y,m,tau,radial=radial,phase=phase)
    geom=model.geometry(p,m,tau,amp=amp)
    x=_cross(p['r'],p['phase'],model.carrier(m),m,tau/y.shape[1])
    g=_gradient(p['r'],p['phase'],m,amp,tau/y.shape[1])
    a=gradient(p,m,tau,amp) if need_gradient else np.zeros((*g.shape,5))
    slot=quad.candidates(p,m,tau,amp=amp,thermal=thermal,sensor=sensor,prior_order=prior_order,**options)
    return p['obs'],p['phase'],p['r'],*geom,x,g,a,slot

def score(data,m,tau,*,clock=3,detune=9,motion=1.,slope=1.,transport=1.,
          shared_extra=1.,joint=True,atten=1.,bridge=1.):
    v,mass=clock_rule(clock)
    d,w=legendre(detune,-1.3,1.3)
    f=_likelihood(*data,v,mass,d,np.log(w),tau,m,motion,slope,transport,shared_extra,joint,atten,bridge)
    if not np.isfinite(f).all():raise ArithmeticError('Invalid endpoint score.')
    return .5*(f[:,0]-f[:,1])

def predict(y,m,tau,*,clock=3,detune=9,motion=1.,slope=1.,transport=1.,
            shared_extra=1.,joint=True,atten=1.,bridge=1.,**options):
    d=build(y,m,tau,need_gradient=slope!=0.,**options)
    return score(d,m,tau,clock=clock,detune=detune,motion=motion,slope=slope,
                 transport=transport,shared_extra=shared_extra,joint=joint,atten=atten,bridge=bridge)
