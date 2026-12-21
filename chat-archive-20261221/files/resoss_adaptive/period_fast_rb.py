"""Unbiased low-cost second label by removing the conditional linear Gaussian part.

A matched empty period_core.draws tuple is required.  Its true latent thermal
realization is already a posterior sample given the Y that it generated.
No independent/mismatched Y is accepted. The global filter code stays frozen.
"""
from common import np
from numba import njit
from math import cos,sin,sqrt,exp,pi
from period_core import TAU,S,quadrature
from period_global_shift import _phi,_save,_pull

DETAILS=('first','second','base','res_plus','res_minus','ED','VL','L','H','H_reflect')

@njit
def _forward(q,p,F,gam,det,nu,sig,eta,clock,err,h,l,m,C,buf,up):
    K=eta.shape[0]
    g=exp(-2.*gam*h)
    b=sqrt(F*(1.-g*g))
    ang=2.*pi*(1 if l==0 else m)/S+h*det
    scale=sqrt(h)*nu
    z=np.zeros(14);z[0]=q;z[1]=p
    for k in range(K):
        yo=sig*err[k,l,0];yi=sig*err[k,l,1]
        for j in range(S):
            a=ang+scale*clock[k,l,j];c=cos(a);s=sin(a)
            r=C[0,j];t=C[1,j]
            x=buf[k,j,l]
            x[0]=c;x[1]=s;x[2]=q
            _save(z,x,3,c,s,g,r,t)
            yo+=r*q;yi+=t*q
            p=g*p+b*eta[k,l,j]
            q,p=c*q+s*p,c*p-s*q
            _phi(z,c,s,g,r,t,b*b)
        U=z[11]+sig*sig;UV=z[12];V=z[13]+sig*sig
        den=U*V-UV*UV
        if not den>0.:raise ArithmeticError('Nonpositive observation covariance')
        i0=V/den;i1=-UV/den;i2=U/den
        Xu=z[7];Yu=z[8];Xv=z[9];Yv=z[10]
        k00=Xu*i0+Xv*i1;k01=Xu*i1+Xv*i2
        k10=Yu*i0+Yv*i1;k11=Yu*i1+Yv*i2
        ru=yo-z[2];rv=yi-z[3]
        z[0]+=k00*ru+k01*rv;z[1]+=k10*ru+k11*rv
        z[4]-=k00*Xu+k01*Xv
        z[5]-=.5*(k00*Yu+k01*Yv+k10*Xu+k11*Xv)
        z[6]-=k10*Yu+k11*Yv
        z[2]=0.;z[3]=0.
        for t in range(7,14):z[t]=0.
        u=up[k,l]
        u[0]=k00;u[1]=k01;u[2]=k10;u[3]=k11
        u[4]=i0;u[5]=i1;u[6]=i2;u[7]=i0*ru+i1*rv;u[8]=i1*ru+i2*rv
    return g,b

@njit
def _obs(z,u,f):
    z[2]=u[7]-u[0]*z[0]-u[2]*z[1]
    z[3]=u[8]-u[1]*z[0]-u[3]*z[1]
    z[7]=-z[4]*u[0]-z[5]*u[2];z[8]=-z[5]*u[0]-z[6]*u[2]
    z[9]=-z[4]*u[1]-z[5]*u[3];z[10]=-z[5]*u[1]-z[6]*u[3]
    z[11]=u[4]-u[0]*z[7]-u[2]*z[8]
    z[12]=u[5]-u[0]*z[9]-u[2]*z[10]
    z[13]=u[6]-u[1]*z[9]-u[3]*z[10]
    f[2]=-u[0]*f[0]-u[2]*f[1]
    f[3]=-u[1]*f[0]-u[3]*f[1]

@njit
def _local(z,x,b,na,nb):
    # Columns a=M P e_q, d=b_eta and their images N a, N d.
    a=x[5];d=x[6];r=x[7];t=x[8]
    e=b*x[1];f=b*x[0]
    na[0]=z[4]*a+z[5]*d+z[7]*r+z[9]*t
    na[1]=z[5]*a+z[6]*d+z[8]*r+z[10]*t
    na[2]=z[7]*a+z[8]*d+z[11]*r+z[12]*t
    na[3]=z[9]*a+z[10]*d+z[12]*r+z[13]*t
    nb[0]=z[4]*e+z[5]*f;nb[1]=z[5]*e+z[6]*f
    nb[2]=z[7]*e+z[8]*f;nb[3]=z[9]*e+z[10]*f
    v=x[4]-a*na[0]-d*na[1]-r*na[2]-t*na[3]
    if v < -1.e-9:raise ArithmeticError('Negative smoothed variance')
    return (x[3]+z[0]*a+z[1]*d+z[2]*r+z[3]*t,z[0]*e+z[1]*f,
            max(0.,v),-e*na[0]-f*na[1])

@njit
def _linear(z,x,b,g,f,na,nb,p,q,r,t):
    # One scalar additive functional p*q_state + q*eta. f is the
    # sensitivity of the conditional future mean to this forecast.
    c=x[0];s=x[1]
    v0=p*x[5]+q*b*s;v1=p*x[6]+q*b*c
    v2=p*x[7];v3=p*x[8]
    u0=p*na[0]+q*nb[0];u1=p*na[1]+q*nb[1]
    u2=p*na[2]+q*nb[2];u3=p*na[3]+q*nb[3]
    value=p*p*x[4]+q*q+v0*(2.*f[0]-u0)+v1*(2.*f[1]-u1)+v2*(2.*f[2]-u2)+v3*(2.*f[3]-u3)
    a=f[0]-u0;d=f[1]-u1
    f[2]-=u2;f[3]-=u3
    f[0]=p+c*a-s*d+r*f[2]+t*f[3]
    f[1]=g*(s*a+c*d)
    _pull(z,c,s,g,r,t,True)
    return value

@njit
def _all(q,p,F,gam,det,nu,sig,eta,clk,err,m,tau,C):
    n,K=clk.shape[:2]
    h=tau/K/S
    buf=np.empty((K,S,2,9));up=np.empty((K,2,9))
    out=np.empty((n,10));mm=np.empty(7)
    z=np.empty((2,14));f=np.empty((2,4))
    na=np.empty((2,4));nb=np.empty((2,4))
    for i in range(n):
        a,b=_forward(q[i,0],p[i,0],F[i,0],gam[i,0],det[i,0],nu[i,0],sig[i,0],
                     eta[i],clk[i],err[i],h,0,m,C[0],buf,up)
        c,d=_forward(q[i,1],p[i,1],F[i,1],gam[i,1],det[i,1],nu[i,1],sig[i,1],
                     eta[i],clk[i],err[i],h,1,m,C[1],buf,up)
        z.fill(0.);f.fill(0.)
        score=ED=VL=L=H=G=0.
        for k in range(K-1,-1,-1):
            _obs(z[0],up[k,0],f[0]);_obs(z[1],up[k,1],f[1])
            for j in range(S-1,-1,-1):
                x=buf[k,j,0];y=buf[k,j,1]
                q1,u,v,cv=_local(z[0],x,b,na[0],nb[0])
                q2,w,s,_=_local(z[1],y,d,na[1],nb[1])
                t=-h*(.5 if k==0 and j==0 else 1.)
                A=t*a*m/b;B=t*c/d
                mm[0]=1.;mm[1]=q1
                for r in range(2,2*m+1):mm[r]=q1*mm[r-1]+(r-1)*v*mm[r-2]
                # Gradient expectation of h_j in both modal coordinate pairs.
                g1=B*m*mm[m-1]*w
                g2=A*mm[m-1]*q2
                g3=A*u*mm[m-1]
                g4=B*mm[m]
                if m>1:
                    g3+=A*(m-1)*cv*mm[m-2]
                    g1+=A*(m-1)*u*mm[m-2]*q2
                    if m==3:g1+=2.*A*cv*q2
                score+=g3*q2+g4*w
                ED+=A*A*mm[2*m-2]*(q2*q2+s)+B*B*mm[2*m]
                VL+=_linear(z[0],x,b,a,f[0],na[0],nb[0],g1,g2,C[0,0,j],C[0,1,j])
                VL+=_linear(z[1],y,d,c,f[1],na[1],nb[1],g3,g4,C[1,0,j],C[1,1,j])
                v1=x[2];v2=y[2];e1=eta[i,k,0,j];e2=eta[i,k,1,j]
                L+=g1*(v1-q1)+g2*(e1-u)+g3*(v2-q2)+g4*(e2-w)
                H+=v1**(m-1)*(A*e1*v2+B*v1*e2)
                r1=2.*q1-v1
                G+=r1**(m-1)*(A*(2.*u-e1)*(2.*q2-v2)+B*r1*(2.*w-e2))
        if VL < -1.e-8:raise ArithmeticError('Negative projected score variance')
        base=score*score-ED+VL
        pos=H-score-L;neg=G-score+L
        out[i,0]=score;out[i,1]=base+.5*(pos**2+neg**2)
        out[i,2]=base;out[i,3]=pos;out[i,4]=neg;out[i,5]=ED;out[i,6]=VL
        out[i,7]=L;out[i,8]=H;out[i,9]=G
    return out

def details(data,m,tau=TAU):
    """Return columns in DETAILS order. Only for matched free simulations."""
    if len(data)!=10 or m not in (1,2,3) or not np.isfinite(tau) or tau<=0:
        raise ValueError('Expected period_core.draws, m in {1,2,3} and tau>0')
    d=tuple(np.asarray(x,dtype=float) for x in data)
    if d[7].ndim!=4:raise ValueError('Expected thermal draws [n,K,2,S]')
    n,K=d[7].shape[:2]
    shapes=[(n,2)]*7+[(n,K,2,S)]*2+[(n,K,2,2)]
    if min(n,K)<1 or any(x.shape!=s or not np.isfinite(x).all() for x,s in zip(d,shapes)):
        raise ValueError('Invalid draw shapes or values')
    if any(np.min(d[i])<=0 for i in (2,3,6)):raise ValueError('Expected positive variances and damping')
    out=_all(*d,int(m),float(tau),quadrature(m))
    if not np.isfinite(out).all():raise ArithmeticError('Nonfinite conditional projection')
    return out

def labels(data,m,tau=TAU):
    """First column exact. Second column is conditionally unbiased for H²-D."""
    return details(data,m,tau)[:,:2].copy()
