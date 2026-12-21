"""Unbiased residual estimate with exact second-mode conditional integration."""
from common import np
from numba import njit
from period_core import S,TAU,quadrature
from period_fast_rb import _forward,_obs,_local,_linear

DETAILS=('first','second','base','A_plus','A_minus','V_plus','V_minus','ED','VL')

@njit
def _variance(x,b,g,f,na,nb,p,q,r,t):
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
    return value

@njit
def _all(q,p,F,gam,det,nu,sig,eta,clk,err,m,tau,C):
    n,K=clk.shape[:2]
    h=tau/K/S
    buf=np.empty((K,S,2,9));up=np.empty((K,2,9))
    out=np.empty((n,9));mm=np.empty(7)
    z=np.empty((2,14));f=np.empty((4,4))
    na=np.empty((2,4));nb=np.empty((2,4))
    for i in range(n):
        a,b=_forward(q[i,0],p[i,0],F[i,0],gam[i,0],det[i,0],nu[i,0],sig[i,0],
                     eta[i],clk[i],err[i],h,0,m,C[0],buf,up)
        c,d=_forward(q[i,1],p[i,1],F[i,1],gam[i,1],det[i,1],nu[i,1],sig[i,1],
                     eta[i],clk[i],err[i],h,1,m,C[1],buf,up)
        z.fill(0.);f.fill(0.)
        score=ED=VL=L=H=G=plus=minus=0.
        for k in range(K-1,-1,-1):
            _obs(z[0],up[k,0],f[0]);_obs(z[1],up[k,1],f[1])
            for h0 in (2,3):
                f[h0,2]=-up[k,1,0]*f[h0,0]-up[k,1,2]*f[h0,1]
                f[h0,3]=-up[k,1,1]*f[h0,0]-up[k,1,3]*f[h0,1]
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
                # Freeze the first mode's conditional sample and analytically
                # integrate every term linear in the second mode's residuals.
                v1=x[2];e1=eta[i,k,0,j]
                r1=2.*q1-v1
                hp=A*v1**(m-1)*e1;hu=B*v1**m
                gp=A*r1**(m-1)*(2.*u-e1);gu=B*r1**m
                L+=g1*(v1-q1)+g2*(e1-u)
                H+=hp*q2+hu*w;G+=gp*q2+gu*w
                plus+=_variance(y,d,c,f[2],na[1],nb[1],hp-g3,hu-g4,C[1,0,j],C[1,1,j])
                minus+=_variance(y,d,c,f[3],na[1],nb[1],gp-g3,gu-g4,C[1,0,j],C[1,1,j])
        if min(VL,plus,minus)<-1.e-8:raise ArithmeticError('Negative projected score variance')
        base=score*score-ED+VL
        pos=H-score-L;neg=G-score+L
        out[i,0]=score;out[i,1]=base+.5*(pos**2+neg**2+plus+minus)
        out[i,2]=base;out[i,3]=pos;out[i,4]=neg
        out[i,5]=plus;out[i,6]=minus;out[i,7]=ED;out[i,8]=VL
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
