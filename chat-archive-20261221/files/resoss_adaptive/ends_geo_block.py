"""Block-integrated polar endpoint likelihood with latent detuning.

Only Y and known design parameters enter predict(). The block Gaussian
model uses nominal period responses and an estimated rotating frame.
"""
from common import np
from period_core import njit
from math import log,exp,sqrt
import ends_geo_model as model
from ends_audit_direct import clock_rule,_mass
from mixture_limit import legendre
from posterior_gate import AMP

@njit
def factor(C,obs,mean,moves,rr):
    # Columns are measured contrast, endpoint shift, detuning,
    # and the two radial intercept cross-covariances.
    K=obs.shape[0]
    L=np.zeros((4,4));A=np.empty((4,4))
    old=np.zeros((4,5));B=np.zeros((4,5));G=np.zeros((5,5))
    ell=0.
    for t in range(K-1):
        if t:
            for j in range(4):
                for l in range(4):
                    a=C[t,2,j,l]
                    for k in range(l):a-=A[j,k]*L[l,k]
                    A[j,l]=a/L[l,l]
        for j in range(4):
            for l in range(j+1):
                a=C[t,1,j,l]+C[t+1,0,j,l]
                if t:
                    for k in range(4):a-=A[j,k]*A[l,k]
                for k in range(l):a-=L[j,k]*L[l,k]
                if j==l:
                    if not a>0.:raise ArithmeticError('Invalid difference covariance.')
                    L[j,l]=sqrt(a);ell+=log(a)
                else:L[j,l]=a/L[l,l]
            for v in range(5):
                if v==0:
                    b=obs[t+1,j]-obs[t,j]-(mean[t,1,j]-mean[t,0,j]+mean[t+1,0,j])
                elif v==1 or v==2:
                    x=2*v-2
                    b=moves[t,x+1,j]-moves[t,x,j]+moves[t+1,x,j]
                else:b=C[0,2,j,2*(v-3)] if t==0 else 0.
                if t:
                    for k in range(4):b-=A[j,k]*old[k,v]
                for k in range(j):b-=L[j,k]*B[k,v]
                B[j,v]=b/L[j,j]
        for j in range(4):
            for l in range(5):
                old[j,l]=B[j,l]
                for k in range(l,5):G[l,k]+=B[j,l]*B[j,k]
    return G,ell

@njit
def _sumexp(x):
    h=np.max(x);s=0.
    for i in range(len(x)):s+=exp(x[i]-h)
    return h+log(s)

@njit
def _score(obs,r,mom,drv,moves,slot,velo,mass,deltas,dweight,tau,
           boundary,jacobian,noise_extra):
    n,K=obs.shape[:2]
    M=slot.shape[2];V=len(velo)
    eps=tau/K
    out=np.zeros((n,2))
    # HH=(observation), UU=(end minus observation), UH=(cross)
    C=np.empty((K,3,4,4));mean=np.empty((K,2,4))
    state=np.empty((2,4))
    ev=np.empty((2,V*2*M*M));det=np.empty(len(deltas))
    centers=np.empty((2,4))
    for i in range(n):
        jac=0.
        if jacobian!=0.:
            for k in range(K):
                for j in range(2):
                    jac+=.5*jacobian*moves[i,k,1,2*j]/r[i,k,j]
        cursor=0
        for t in range(V):
            speed=velo[t]
            for p in range(M):
                for q in range(M):
                    for k in range(4):
                        state[0,k]=slot[i,0,p,k];state[1,k]=slot[i,1,q,k]
                    prior=state[0,3]+state[1,3]+mass[t]-log(2.)
                    for shared in range(2):
                        for k in range(K):
                            for l in range(4):
                                c=l//2
                                D=state[c,0];gam=state[c,1];sig=state[c,2]
                                radius=r[i,k,c]
                                mean[k,0,l]=(gam*drv[i,k,l,0]+D*drv[i,k,l,1]+
                                    speed*drv[i,k,l,2]+sig*drv[i,k,l,3])
                                mean[k,1,l]=eps*(-gam*radius+.5*D/radius)if l%2==0 else 0.
                                sensor=sig if l%2==0 else sig/(radius*radius)
                                for j in range(4):
                                    for u in range(3):
                                        a=D*mom[i,k,u,l,j,0]
                                        if shared or l//2==j//2:
                                            a+=speed*mom[i,k,u,l,j,1]
                                        if j==l:
                                            var=sensor+noise_extra[i,k,l]
                                            a+=-var if u==2 else var
                                        C[k,u,l,j]=a
                        G,ell=factor(C,obs[i],mean,moves[i],r[i])
                        logprior=prior-.5*(ell+G[0,0]+G[1,1])
                        for c in range(2):
                            j=2*c
                            v=C[0,0,j,j]-G[3+c,3+c]
                            if v<=0.:raise ArithmeticError('Invalid intercept variance.')
                            centers[c,0]=obs[i,0,j]-mean[0,0,j]-G[0,3+c]
                            centers[c,1]=moves[i,0,0,j]-G[1,3+c]
                            centers[c,2]=moves[i,0,2,j]-G[2,3+c]
                            centers[c,3]=sqrt(v)
                        for side in range(2):
                            sign=1.-2.*side
                            for h in range(len(deltas)):
                                z=deltas[h]
                                v=dweight[h]+z*(G[0,2]-sign*G[1,2]-.5*z*G[2,2])
                                if boundary:
                                    for c in range(2):
                                        a=centers[c]
                                        v+=_mass(a[0]-sign*a[1]-z*a[2],a[3],True)
                                det[h]=v
                            ev[side,cursor]=logprior+sign*(G[0,1]+jac)+_sumexp(det)
                        cursor+=1
        for side in range(2):
            out[i,side]=_sumexp(ev[side])
    return out

def score(pilot,geom,m,tau,*,thermal=1,clock=2,sensor=3,adaptive=True,detune=5,
          boundary=True,jacobian=0.,extra=None):
    if detune>0:
        delta,dweight=legendre(detune,-1.3,1.3)
    else:delta,dweight=np.array([0.]),np.array([1.])
    speed,mass=clock_rule(clock)
    slot=model.candidates(pilot,m,thermal,sensor,adaptive)
    noise=np.zeros_like(pilot['obs'])if extra is None else extra
    out=_score(pilot['obs'],pilot['r'],*geom,slot,speed,mass,delta,np.log(dweight),
               tau,boundary,jacobian,noise)
    if not np.isfinite(out).all():raise ArithmeticError('Invalid endpoint evidence.')
    return out

def evidence(y,m,tau,*,thermal=1,clock=2,sensor=3,adaptive=True,detune=5,boundary=True,
             jacobian=0.,within=True,response=True,amp=AMP,bias=1.,**kwargs):
    pilot=model.chart(y,m,tau,**kwargs)
    geom=model.geometry(pilot,m,tau,within=within,response=response,amp=amp,bias=bias)
    return score(pilot,geom,m,tau,thermal=thermal,clock=clock,sensor=sensor,adaptive=adaptive,
                 detune=detune,boundary=boundary,jacobian=jacobian)

def predict(y,m,tau,**kwargs):
    out=evidence(y,m,tau,**kwargs)
    return .5*(out[:,0]-out[:,1])
