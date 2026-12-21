"""Period-level Stein control for period_coarse.generate(..., variant="full").

Only first derivatives of the continuous piecewise interpolants are used.
The conditional expectations of both labels given *this surrogate's outputs*
are exactly preserved. There is no claim of exactness for the microstep model.
The coefficients must be fixed, e.g. chosen using independent pilot data.
"""
from math import cos,sin,sqrt,exp,expm1
import numpy as np
from numba import njit
import period_coarse as pc
from period_coarse import _where,_force_features,_tables,draws,compress
from period_coarse import TAU,XMAX,F1MAX,DX,DM,DF,AMAX,S


@njit(inline="always")
def _read_jet(u,row,x,a,loss,T,corr,basis,val,der):
    """Return readout and its derivative in x, including the quadratic split."""
    i,p=_where(a*a,0.,DM,T.shape[0])
    j,q=_where(x,-XMAX,DX,T.shape[1])
    jac=1./DX if abs(x)<XMAX else 0.
    r=a*row[1];s=a*row[2];v=a*row[3]
    basis[0]=x*x;basis[1]=r;basis[2]=s;basis[3]=v
    basis[4]=r*r-a*a;basis[5]=s*s-a*a;basis[6]=v*v-a*a
    basis[7]=r*s;basis[8]=r*v;basis[9]=s*v
    for l in range(4):
        z=(1.-p)*T[i,j,10,l]+p*T[i+1,j,10,l]
        dz=(1.-p)*T[i,j,11,l]+p*T[i+1,j,11,l]
        z+=x*dz
        for k in range(10):
            r0=(1.-p)*T[i,j,k,l]+p*T[i+1,j,k,l]
            r1=(1.-p)*T[i,j+1,k,l]+p*T[i+1,j+1,k,l]
            y=(1.-q)*r0+q*r1
            z+=basis[k]*y
            dz+=basis[k]*jac*(r1-r0)
            if k==0:dz+=2.*x*y
        val[l]=z;der[l]=dz
    read=(u*(complex(val[0],val[1])+loss*corr[0])+
          u.conjugate()*(complex(val[2],val[3])+loss*corr[1]))
    slope=u*complex(der[0],der[1])+u.conjugate()*complex(der[2],der[3])
    return read,slope


@njit
def _full(q,p,th,gamma,det,nu,sigma,z,m,tau,shared,phase,drift,heat,force):
    n,K=z.shape[:2];eps=tau/K;h=eps/S
    y=np.empty((n,K,2),dtype=np.complex128)
    # cols: H, H²-D, T, T0, D_v H, D_v T0, E_no_clock, E_clock
    aux=np.empty((n,8))
    clock=np.empty(2);amp=np.empty(2);loss=np.empty(2);weight=np.empty(2)
    x=np.empty(2);dx=np.empty(2);u=np.empty(2,dtype=np.complex128)
    mon=np.zeros((2,6));basis=np.zeros(10)
    A=np.empty(16);dA=np.empty(16);d=np.empty(4);dd=np.empty(4)
    V=np.empty(4);dV=np.empty(4)
    numer=np.empty(2);denom=np.empty(2);v=np.empty(2)
    for i in range(n):
        for j in range(2):
            u[j]=complex(q[i,j],-p[i,j])/sqrt(2.)
            loss[j]=gamma[i,j]*eps
            amp[j]=sqrt(.5*th[i,j]*(-expm1(-2*loss[j])))
            clock[j]=nu[i,j]*sqrt(eps)
            weight[j]=-h*exp(-2*gamma[i,j]*h)/sqrt(th[i,j]*(-expm1(-4*gamma[i,j]*h)))
        H=D=T=T0=dH=dT0=U=Ueff=0.
        for k in range(K):
            u0,u1=u[0],u[1]
            _force_features(u0,u1,m,mon)
            for j in range(2):
                x[j]=clock[j]*z[i,k,j,0]+eps*det[i,j]
                rr=1j*2.**(-.5*(m+1))*(m*u0.conjugate()**(m-1)*u1 if j==0 else u0**m)
                motion=1j*nu[i,j]*u[j]
                inv=1./(gamma[i,j]*th[i,j])
                numer[j]=(rr*motion.conjugate()).real*inv
                denom[j]=(motion*motion.conjugate()).real*inv
                U+=eps*(rr*rr.conjugate()).real*inv
            if shared[i]:
                v[0]=v[1]=sqrt(eps)*(numer[0]+numer[1])/(1.+denom[0]+denom[1])
            else:
                for j in range(2):v[j]=sqrt(eps)*numer[j]/(1.+denom[j])
            for j in range(2):
                dx[j]=clock[j]*v[j]
                Ueff-=sqrt(eps)*numer[j]*v[j]
            l1,a1=_where(x[0],-F1MAX,DF,force.shape[0])
            l2,a2=_where(x[1],-XMAX,DF,force.shape[1])
            da1=dx[0]/DF if abs(x[0])<F1MAX else 0.
            da2=dx[1]/DF if abs(x[1])<XMAX else 0.
            for j in range(2):
                row=z[i,k,j]
                mean,slope=_read_jet(u[j],row,x[j],clock[j],loss[j],phase[j],drift[j],basis,V,dV)
                g=amp[j];sig=sigma[i,j]
                ix,t=_where(x[j],-XMAX,DX,heat.shape[1])
                dt=dx[j]/DX if abs(x[j])<XMAX else 0.
                for l in range(16):
                    A[l]=(1.-t)*heat[j,ix,l]+t*heat[j,ix+1,l]
                    dA[l]=dt*(heat[j,ix+1,l]-heat[j,ix,l])
                b00=sqrt(sig*sig+g*g*A[8])
                b10=g*g*A[10]/b00
                b11=sqrt(sig*sig+g*g*A[11]-b10*b10)
                db00=.5*g*g*dA[8]/b00
                db10=(g*g*dA[10]-db00*b10)/b00
                db11=(.5*g*g*dA[11]-b10*db10)/b11
                nf=2*m if j==0 else m+1
                f0=(m if j==0 else 1.)*mon[j,0]
                for l in range(4):
                    value=grad=0.
                    for r in range(nf):
                        w00=force[l1,l2,j,r,l]
                        w01=force[l1,l2+1,j,r,l]
                        w10=force[l1+1,l2,j,r,l]
                        w11=force[l1+1,l2+1,j,r,l]
                        left=(1.-a2)*w00+a2*w01
                        right=(1.-a2)*w10+a2*w11
                        value+=mon[j,r]*((1.-a1)*left+a1*right)
                        grad+=mon[j,r]*(da1*(right-left)+da2*((1.-a1)*(w01-w00)+a1*(w11-w10)))
                    if k==0:
                        value-=.5*f0*A[12+l]
                        grad-=.5*f0*dA[12+l]
                    d[l]=weight[j]*value
                    dd[l]=weight[j]*grad
                d[2]=g*d[2]/b00
                d[3]=(g*d[3]-b10*d[2])/b11
                dd[2]=(g*dd[2]-db00*d[2])/b00
                dd[3]=(g*dd[3]-db11*d[3]-db10*d[2]-b10*dd[2])/b11
                for l in range(4):
                    H+=d[l]*row[4+l]
                    D+=d[l]*d[l]
                    dH+=dd[l]*row[4+l]
                e=row[4];f=row[5];er=row[6];ei=row[7]
                source=complex(A[0]*e+A[1]*f,A[2]*e+A[3]*f)
                end=exp(-loss[j])*u[j]+g*source
                y[i,k,j]=mean+complex(g*(A[4]*e+A[5]*f)+b00*er,
                                         g*(A[6]*e+A[7]*f)+b10*er+b11*ei)
                # Tangent directions of the endpoint-preserving, then
                # observation-preserving innovation change.
                rhs0=dx[j]*end.imag/g-(dA[0]*e+dA[1]*f)
                rhs1=-dx[j]*end.real/g-(dA[2]*e+dA[3]*f)
                detQ=A[0]*A[3]-A[1]*A[2]
                if not detQ>0.:raise ArithmeticError("heat root singular")
                ve=(A[3]*rhs0-A[1]*rhs1)/detQ
                vf=(A[0]*rhs1-A[2]*rhs0)/detQ
                ver=-(dx[j]*slope.real+g*(dA[4]*e+dA[5]*f+A[4]*ve+A[5]*vf)+db00*er)/b00
                vei=-(dx[j]*slope.imag+g*(dA[6]*e+dA[7]*f+A[6]*ve+A[7]*vf)
                         +db10*er+db11*ei+b10*ver)/b11
                # Minus the divergence equals the sum of log-volume derivatives.
                jac=(dA[0]*A[3]+dA[3]*A[0]-dA[1]*A[2]-dA[2]*A[1])/detQ+db00/b00+db11/b11
                T+=ve*e+vf*f+ver*er+vei*ei+jac
                dH+=ve*d[0]+vf*d[1]+ver*d[2]+vei*d[3]
                if j==0 or not shared[i]:
                    T+=v[j]*row[0]
                    T0+=v[j]*row[0]
                    dT0+=v[j]*v[j]
                w=-1j*dx[j]*u[j]/sqrt(eps*gamma[i,j]*th[i,j])
                T0+=w.real*e+w.imag*f
                dT0+=w.real*ve+w.imag*vf
                u[j]=complex(cos(x[j]),sin(x[j]))*end
        aux[i,0]=H;aux[i,1]=H*H-D
        aux[i,2]=T;aux[i,3]=T0
        aux[i,4]=dH;aux[i,5]=dT0
        aux[i,6]=U;aux[i,7]=U+Ueff
    return y,aux

def controls(data,m,tau=TAU,shared=None):
    """Raw control components. Input may be compact or period_core draws.
    The default sharing mask is valid for the supplied continuous priors.
    Supply the actual mask for externally constructed samples.
    """
    if len(data)==10:data=compress(data,m,tau)
    q,p,th,gamma,det,nu,sigma,z=data
    n,K=z.shape[:2]
    if m not in (1,2,3) or tau<=0.:raise ValueError("invalid m or tau")
    if z.shape!=(n,K,2,8) or K<1 or n<1:raise ValueError("invalid z shape")
    if np.max(nu**2)*(tau/K)>AMAX:raise ValueError("clock variance outside table interval")
    if np.min(gamma)<=0 or np.min(th)<=0 or np.min(sigma)<=0:
        raise ValueError("all damping and noise levels must be positive")
    ties=(z[:,:,0,0]==z[:,:,1,0]).all(axis=1)
    if shared is None:shared=ties
    shared=np.asarray(shared,dtype=bool)
    if shared.shape!=(n,) or np.any(shared & ~ties):
        raise ValueError("inconsistent shared mask")
    y,aux=_full(*data,m,tau,shared,*_tables(m))
    if not (np.isfinite(y).all() and np.isfinite(aux).all()):
        raise ArithmeticError("nonfinite trajectory")
    return y,aux


def combine(aux,scale=1.):
    """Use one fixed scale or two scales, first and second supervision."""
    a,b=np.broadcast_to(np.asarray(scale,dtype=float),(2,))
    H,L,T,T0,dH,dT0=aux.T[:6]
    return np.column_stack([H+a*T,L+2.*b*(H*T-dH)+b*b*(T0*T-dT0)])


def generate(data,m,tau=TAU,scale=1.,shared=None):
    """Returns y, labels[:,2]. Use controls to inspect raw components."""
    y,aux=controls(data,m,tau=tau,shared=shared)
    return y,combine(aux,scale)


def batch(n,K,m,seed,tau=TAU,clock="mix",scale=1.):
    return generate(draws(n,K,m,seed,clock),m,tau=tau,scale=scale)
