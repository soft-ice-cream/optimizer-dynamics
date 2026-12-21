"""Second-order force transfer inside one period of period_coarse.
'resonant' accounts only for DR[R]. 'frozen' uses all retained sin/cos
impulses with zero clock offsets. No modifications of the frozen base.
"""
from functools import lru_cache
from math import sin,cos,sqrt,exp,expm1
import numpy as np
from numba import njit
import period_coarse as pc
from period_coarse import TAU,XMAX,F1MAX,DX,DF,S,_where,_force_features,_interpolate

def _mul(a,b):
    terms={}
    for f,k in a.items():
        for t,v in b.items():
            name=tuple(i+j for i,j in zip(f,t))
            terms[name]=terms.get(name,0.)+k*v
    return terms

def _add(a,b):
    merged=a.copy()
    for f,k in b.items():merged[f]=merged.get(f,0.)+k
    return merged

def _amp(a,k):
    return {name:v*k for name,v in a.items()}

def _power(a,m):
    if m<0:return {}
    f={(0,0,0,0):np.ones(S)}
    for _ in range(m):f=_mul(f,a)
    return f

def _second_weights(m,x=0.,y=0.,half=False):
    # Expand dF(q(t))[sum_{r<t} F(q(r)) sin(phi_t-phi_r)].
    t=np.arange(S)
    phase=np.stack([pc.PHASE+t*x/S,m*pc.PHASE+t*y/S],axis=0)
    q0={(1,0,0,0):np.cos(phase[0]),(0,1,0,0):np.sin(phase[0])}
    q1={(0,0,1,0):np.cos(phase[1]),(0,0,0,1):np.sin(phase[1])}
    F=[_amp(_mul(_power(q0,m-1),q1),m),_power(q0,m)]
    H=[]
    for i in range(2):
        kernel=np.tril(np.sin(phase[i,:,None]-phase[i,None,:]),-1)
        if half:kernel[:,0]*=.5
        H.append({name:kernel@v for name,v in F[i].items()})
    D00=_amp(_mul(_power(q0,m-2),q1),m*(m-1))
    D01=_amp(_power(q0,m-1),m)
    T=(_add(_mul(D00,H[0]),_mul(D01,H[1])),_mul(D01,H[0]))
    # The output of the kick at t=0 has no first variation in its force.
    # Its half weight therefore matters only as the inner (r=0) impulse.
    basis=[]
    for j,(f,v) in enumerate([(1,x),(m,y)]):
        U,_,_,L,_=pc._heat_maps(f,[v])
        W=np.concatenate([U[0],L[0]],0)
        basis.append({name:W@T[j][name] for name in sorted(T[j])})
    return basis

@lru_cache(None)
def _second_table(m):
    full=_second_weights(m)
    half=_second_weights(m,half=True)
    out=np.zeros((2,2,18,4))
    powers=np.zeros((2,18,4),np.int64)
    size=np.empty(2,dtype=np.int64)
    for j in range(2):
        size[j]=len(full[j])
        for r,name in enumerate(full[j]):
            powers[j,r]=name
            out[0,j,r]=half[j][name]
            out[1,j,r]=full[j][name]
    return out,powers,size


@njit
def _adjust(q,p,th,gamma,det,nu,sigma,z,m,tau,theta,resonant,heat,force,table,powers,size,write):
    n,K=z.shape[:2];eps=tau/K;h=eps/S
    out=np.empty(n)
    clock=np.empty(2);amp=np.empty(2);loss=np.empty(2);weight=np.empty(2)
    x=np.empty(2);u=np.empty(2,dtype=np.complex128)
    mon=np.empty((2,6));P=np.empty((4,6));A=np.empty(16);d=np.zeros(4)
    first=np.zeros(2)
    for i in range(n):
        for j in range(2):
            u[j]=complex(q[i,j],-p[i,j])/sqrt(2.)
            loss[j]=exp(-gamma[i,j]*eps)
            amp[j]=sqrt(.5*th[i,j]*(-expm1(-2*gamma[i,j]*eps)))
            clock[j]=nu[i,j]*sqrt(eps)
            weight[j]=-h*exp(-2*gamma[i,j]*h)/sqrt(th[i,j]*(-expm1(-4*gamma[i,j]*h)))
        total=0.
        for k in range(K):
            u0,u1=u[0],u[1]
            for j in range(2):
                x[j]=clock[j]*z[i,k,j,0]+eps*det[i,j]
                P[2*j,1]=sqrt(2.)*u[j].real
                P[2*j+1,1]=-sqrt(2.)*u[j].imag
            for l in range(4):
                P[l,0]=1.
                for r in range(2,2*m):P[l,r]=P[l,r-1]*P[l,1]
            if write:_force_features(u0,u1,m,mon)
            l1,a1=_where(x[0],-F1MAX,DF,force.shape[0])
            l2,a2=_where(x[1],-XMAX,DF,force.shape[1])
            for j in range(2):
                row=z[i,k,j];g=amp[j];sig=sigma[i,j]
                ix,t=_where(x[j],-XMAX,DX,heat.shape[1])
                for l in range(16):
                    A[l]=(1.-t)*heat[j,ix,l]+t*heat[j,ix+1,l]
                if resonant:
                    cp=1j*2.**(-.5*(m+1))
                    a=cp*m*u0.conjugate()**(m-1)*u1
                    b=cp*u0**m
                    r2=cp*m*(u0.conjugate()**(m-1)*b if j==0 else u0**(m-1)*a)
                    if j==0 and m>1:
                        r2+=cp*m*(m-1)*u0.conjugate()**(m-2)*a.conjugate()*u1
                    d[0]=eps*eps*r2.real/g;d[1]=eps*eps*r2.imag/g
                    d[2]=d[3]=0.
                else:
                    group=0 if k==0 else 1
                    for l in range(4):d[l]=0.
                    for r in range(size[j]):
                        feat=(P[0,powers[j,r,0]]*P[1,powers[j,r,1]]*
                              P[2,powers[j,r,2]]*P[3,powers[j,r,3]])
                        for l in range(4):
                            d[l]+=feat*table[group,j,r,l]
                    for l in range(4):d[l]*=-2*h*weight[j]
                    b00=sqrt(sig*sig+g*g*A[8])
                    b10=g*g*A[10]/b00
                    b11=sqrt(sig*sig+g*g*A[11]-b10*b10)
                    d[2]=g*d[2]/b00
                    d[3]=(g*d[3]-b10*d[2])/b11
                for l in range(4):
                    total+=row[4+l]*d[l]
                    if write:row[4+l]+=.5*theta[i]*theta[i]*d[l]
                e=row[4];f=row[5]
                if write:
                    nf=2*m if j==0 else m+1
                    f0=(m if j==0 else 1.)*mon[j,0]
                    for l in range(2):
                        value=0.
                        for r in range(nf):
                            value+=mon[j,r]*_interpolate(force[:,:,j],l1,l2,a1,a2,r,l)
                        if k==0:value-=.5*f0*A[12+l]
                        first[l]=weight[j]*value
                    e+=theta[i]*first[0];f+=theta[i]*first[1]
                source=complex(A[0]*e+A[1]*f,A[2]*e+A[3]*f)
                u[j]=complex(cos(x[j]),sin(x[j]))*(loss[j]*u[j]+g*source)
        out[i]=total
    return out


def _run(data,m,tau,mode,t,write):
    if mode not in ("resonant","frozen"):raise ValueError(mode)
    return _adjust(*data,m,tau,t,mode=="resonant",*pc._tables(m)[2:],*_second_table(m),write)


def correction(data,m,tau=TAU,mode="frozen"):
    """Second-label increments for either raw or Stein-shifted labels."""
    if len(data)==10:data=pc.compress(data,m,tau)
    ans=_run(data,m,tau,mode,np.zeros(len(data[0])),False)
    if not np.isfinite(ans).all():raise ArithmeticError("nonfinite correction")
    return ans


def generate(data,m,tau=TAU,theta=None,mode="frozen",shift=False,scale=1.):
    """Output observations only if theta is supplied, else (observations, labels)."""
    if len(data)==10:data=pc.compress(data,m,tau)
    if theta is None:
        if shift:
            import period_coarse_shift as sh
            y,L=sh.generate(data,m,tau=tau,scale=scale)
        else:
            y,L,_=pc.generate(data,m,tau=tau)
        L[:,1]+=correction(data,m,tau=tau,mode=mode)
        return y,L
    if m not in (1,2,3) or tau<=0.:raise ValueError("invalid frequency or duration")
    t=np.broadcast_to(np.asarray(theta,dtype=float),(len(data[0]),)).copy()
    changed=(*data[:-1],data[-1].copy())
    _run(changed,m,tau,mode,t,True)
    return pc.generate(changed,m,tau=tau,theta=t)


def batch(n,K,m,seed,tau=TAU,clock="mix",theta=None,mode="frozen",shift=False,scale=1.):
    return generate(pc.draws(n,K,m,seed,clock),m,tau,theta,mode,shift,scale)
