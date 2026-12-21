"""Implicit local-volume correction in a phase/amplitude chart.

The drift is linearized at an observed smoothed phase and amplitude.
The period-average state enters the transition drift and is eliminated
using the measurement itself. This changes both the contrast noise
covariance and the parameter-dependent volume of the transformed data.
"""
from common import np
from period_core import njit
from math import sin,cos,log,exp,sqrt
from ends_geo_block import factor,_sumexp
from ends_audit_direct import clock_rule,_mass
from mixture_limit import legendre
from posterior_gate import AMP
import ends_geo_model as model

@njit
def _det4(A):
    # Expansion along the first two rows.
    t=0.
    for j in range(4):
        for l in range(j+1,4):
            p=0
            while p==j or p==l:p+=1
            q=6-j-l-p
            term=(A[0,j]*A[1,l]-A[0,l]*A[1,j])*(A[2,p]*A[3,q]-A[2,q]*A[3,p])
            t+=term if (j+l)%2==1 else -term
    return t

@njit
def _gradient(radius,phase,m,amp,eps):
    n,K=radius.shape[:2]
    H=np.empty((n,K,4,4))
    fac=amp*eps*2.**(-.5*(m+1))
    for i in range(n):
        for k in range(K):
            r=radius[i,k,0];t=radius[i,k,1]
            psi=phase[i,k,1]-m*phase[i,k,0]
            x=fac*m*r**(m-1)*t
            y=fac*r**m
            for l in range(4):
                if l==0:d=-x*sin(psi);u=m-1.;v=1.;g=-x*cos(psi)
                elif l==1:d=x*cos(psi)/r;u=m-2.;v=1.;g=-x*sin(psi)/r
                elif l==2:d=y*sin(psi);u=float(m);v=0.;g=y*cos(psi)
                else:d=y*cos(psi)/t;u=float(m);v=-1.;g=-y*sin(psi)/t
                H[i,k,l,0]=u*d/r;H[i,k,l,2]=v*d/t
                H[i,k,l,1]=-m*g;H[i,k,l,3]=g
    return H

@njit
def _solve(obs,phase,r,mom,drv,moves,grad,slot,velo,mass,deltas,dweight,tau,m,
           boundary,jacobian,linear,atten,bridge,variance,refine):
    n,K=obs.shape[:2]
    M=slot.shape[2];V=len(velo)
    eps=tau/K
    out=np.zeros((n,2))
    C=np.empty((K,3,4,4));mean=np.empty((K,2,4))
    state=np.empty((2,4));centers=np.empty((2,4))
    ev=np.empty((2,V*2*M*M));det=np.empty(len(deltas))
    J=np.empty((4,4));H=np.empty((4,4));U=np.empty((4,4))
    v_sensor=np.empty(4);residual=np.empty(4)
    B=np.empty((4,4));BH=np.empty((4,4));T=np.empty((4,4))
    step=np.empty(4)
    aux=np.zeros((K,4,4))
    for i in range(n):
        cursor=0
        for t in range(V):
            speed=velo[t]
            for p in range(M):
                for q in range(M):
                    for k in range(4):
                        state[0,k]=slot[i,0,p,k];state[1,k]=slot[i,1,q,k]
                    prior=state[0,3]+state[1,3]+mass[t]-log(2.)
                    for shared in range(2):
                        for side in range(2):
                            sign=1.-2.*side
                            logjac=0.
                            for k in range(K):
                                r1=r[i,k,0];r2=r[i,k,1]
                                # Average-phase decorrelation of the relative
                                # resonant angle at one period's time scale.
                                nu=state[0,0]*(m/r1)**2+state[1,0]/r2**2
                                if not shared:nu+=2.*m*m*speed
                                f=sign*exp(-atten*eps*nu/12.)
                                for l in range(4):
                                    c=l//2
                                    D=state[c,0];gam=state[c,1];sig=state[c,2]
                                    rho=r[i,k,c]
                                    a=gam*drv[i,k,l,0]+D*drv[i,k,l,1]+speed*drv[i,k,l,2]+sig*drv[i,k,l,3]
                                    b=eps*(-gam*rho+.5*D/rho)if l%2==0 else 0.
                                    mean[k,0,l]=a+f*moves[i,k,0,l]
                                    mean[k,1,l]=b+f*moves[i,k,1,l]
                                    step[l]=mean[k,1,l]
                                    aux[k,2,l]=moves[i,k,2,l]
                                    aux[k,3,l]=moves[i,k,3,l]
                                    v_sensor[l]=sig if l%2==0 else sig/(rho*rho)
                                    residual[l]=obs[i,k,l]-(phase[i,k,c]if l%2 else rho)
                                    for j in range(4):
                                        y=f*grad[i,k,l,j]
                                        if l==j and l%2==0:y-=eps*(gam+.5*D/(rho*rho))
                                        J[l,j]=linear*y
                                        H[l,j]=(1. if l==j else 0.)-.5*J[l,j]
                                        U[l,j]=(-1. if l==j else 0.)-.5*J[l,j]
                                        for u in range(3):
                                            a=D*mom[i,k,u,l,j,0]
                                            if shared or c==j//2:
                                                a+=speed*mom[i,k,u,l,j,1]
                                            C[k,u,l,j]=a
                                if jacobian:
                                    logjac+=jacobian*log(max(abs(_det4(H)),1.e-15))
                                for l in range(4):
                                    a=b=c=0.
                                    for j in range(4):
                                        a+=J[l,j]*residual[j]
                                        b+=J[l,j]*step[j]
                                        c+=J[l,j]*moves[i,k,3,j]
                                    mean[k,1,l]+=refine*a
                                    mean[k,0,l]+=.5*refine*a-bridge*b/12.
                                    aux[k,2,l]-=bridge*c/12.
                                if bridge!=0.:
                                    # The readout mean of a locally linear path
                                    # uses H <- H - (J/12) B; final B is fixed.
                                    for a in range(4):
                                        for b in range(4):
                                            B[a,b]=C[k,0,a,b]+C[k,1,a,b]+C[k,2,a,b]+C[k,2,b,a]
                                            BH[a,b]=C[k,2,a,b]+C[k,0,a,b]
                                    for a in range(4):
                                        for b in range(4):
                                            v=0.
                                            for j in range(4):v+=J[a,j]*B[j,b]
                                            T[a,b]=v
                                    z=bridge/12.
                                    for a in range(4):
                                        for b in range(4):
                                            v=0.;u=0.;h=0.
                                            for j in range(4):
                                                v+=J[a,j]*BH[j,b]
                                                u+=J[b,j]*BH[j,a]
                                                h+=T[a,j]*J[b,j]
                                            delta=-z*(v+u)+z*z*h
                                            C[k,0,a,b]+=delta
                                            C[k,1,a,b]+=delta+z*(T[a,b]+T[b,a])
                                            C[k,2,a,b]-=delta+z*T[b,a]
                                for a in range(4):
                                    for b in range(4):
                                        hh=0.;uu=0.;uh=0.
                                        for j in range(4):
                                            hh+=H[a,j]*H[b,j]*v_sensor[j]
                                            uu+=U[a,j]*U[b,j]*v_sensor[j]
                                            uh+=U[a,j]*H[b,j]*v_sensor[j]
                                        if variance!=0. and a==b and a%2==0:
                                            rho=r[i,k,a//2]
                                            angle_var=speed*eps*(1. if a==0 else m*m)
                                            extra=variance*rho*rho*angle_var**2/180.
                                            hh+=extra;uu+=extra;uh-=extra
                                        C[k,0,a,b]+=hh;C[k,1,a,b]+=uu;C[k,2,a,b]+=uh
                            G,ell=factor(C,obs[i],mean,aux,r[i])
                            logprior=prior-.5*(ell+G[0,0])+logjac
                            for c in range(2):
                                j=2*c
                                v=C[0,0,j,j]-G[3+c,3+c]
                                if v<=0.:raise ArithmeticError('Invalid intercept variance.')
                                centers[c,0]=obs[i,0,j]-mean[0,0,j]-G[0,3+c]
                                centers[c,2]=aux[0,2,j]-G[2,3+c]
                                centers[c,3]=sqrt(v)
                            for h in range(len(deltas)):
                                z=deltas[h]
                                v=dweight[h]+z*(G[0,2]-.5*z*G[2,2])
                                if boundary:
                                    for c in range(2):
                                        a=centers[c]
                                        v+=_mass(a[0]-z*a[2],a[3],True)
                                det[h]=v
                            ev[side,cursor]=logprior+_sumexp(det)
                        cursor+=1
        for side in range(2):
            out[i,side]=_sumexp(ev[side])
    return out

def score(pilot,geom,m,tau,*,amp=AMP,thermal=1,clock=2,sensor=0,adaptive=True,
          detune=5,boundary=True,jacobian=1.,linear=1.,atten=1.,bridge=1.,variance=1.,refine=1.):
    if detune>0:
        delta,dweight=legendre(detune,-1.3,1.3)
    else:delta,dweight=np.array([0.]),np.array([1.])
    speed,mass=clock_rule(clock)
    slot=model.candidates(pilot,m,thermal,sensor,adaptive)
    grad=_gradient(pilot['r'],pilot['phase'],m,amp,tau/pilot['obs'].shape[1])
    out=_solve(pilot['obs'],pilot['phase'],pilot['r'],*geom,grad,slot,speed,mass,delta,np.log(dweight),
               tau,m,boundary,jacobian,linear,atten,bridge,variance,refine)
    if not np.isfinite(out).all():raise ArithmeticError('Invalid endpoint evidence.')
    return out

def evidence(y,m,tau,*,amp=AMP,within=True,response=True,bias=1.,phase='filter',radial='smooth',
            radius_blur=1.,shrink=1.,radial_gain=1.,**kwargs):
    pilot=model.chart(y,m,tau,phase=phase,radial=radial,radius_blur=radius_blur,
                      shrink=shrink,radial_gain=radial_gain)
    geom=model.geometry(pilot,m,tau,within=within,response=response,amp=amp,bias=bias)
    return score(pilot,geom,m,tau,amp=amp,**kwargs)

def predict(y,m,tau,**kwargs):
    out=evidence(y,m,tau,**kwargs)
    return .5*(out[:,0]-out[:,1])
