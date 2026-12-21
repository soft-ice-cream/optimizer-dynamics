"""Full-window Gaussian disturbance smoother for period_core's first score.

labels(data, m, tau=.72) reconstructs Y from the supplied free simulation draws.
from_observations(data, m, y, tau=.72) uses only (q0,p0,F,gam,det,nu,sig,clock,Y).
Both return E[H | initial state, static parameters, clocks, all demodulated Y].
No period endpoint or thermal innovation is conditioned on.
"""
from common import np
from period_core import S,TAU,quadrature
from numba import njit
from math import cos,sin,pi,sqrt,exp

@njit
def _filter(q,p,F,gam,det,nu,sig,eta,clk,err,y,l,m,h,C,store,updates,terms):
    K=clk.shape[0]
    simulate=len(y)==0
    g=exp(-2.*gam*h)
    b=sqrt(F*(1.-g*g))
    w=-h*g/b
    ang=2.*pi*(1 if l==0 else m)/S+h*det
    scale=sqrt(h)*nu
    qt=q;pt=p
    # X, XY, Y are the prior state covariance entries in order qq, qp, pp.
    X=XY=Y=0.
    for k in range(K):
        # The two accumulated quadratures start at deterministic zero.
        u=v=0.
        Xu=Yu=Xv=Yv=U=UV=V=0.
        yo=yi=0.
        if simulate:
            yo=sig*err[k,l,0];yi=sig*err[k,l,1]
        for j in range(S):
            a=ang+scale*clk[k,l,j]
            c=cos(a);s=sin(a)
            r=C[0,j];t=C[1,j]
            if simulate:
                yo+=r*qt;yi+=t*qt
                pt=g*pt+b*eta[k,l,j]
                qt,pt=c*qt+s*pt,c*pt-s*qt
            # Save the mean of q and column M P[:,q] before each innovation.
            store[k,j,0]=c;store[k,j,1]=s
            store[k,j,2]=q;store[k,j,3]=X
            store[k,j,4]=c*X+s*g*XY;store[k,j,5]=c*g*XY-s*X
            store[k,j,6]=Xu+r*X;store[k,j,7]=Xv+t*X
            u+=r*q;v+=t*q
            q,p=c*q+s*g*p,c*g*p-s*q
            U+=2.*r*Xu+r*r*X
            V+=2.*t*Xv+t*t*X
            UV+=r*Xv+t*Xu+r*t*X
            a=Xu+r*X;d=g*(Yu+r*XY)
            Xu,Yu=c*a+s*d,c*d-s*a
            a=Xv+t*X;d=g*(Yv+t*XY)
            Xv,Yv=c*a+s*d,c*d-s*a
            Y=Y*g*g+b*b;XY*=g
            cc=c*c;ss=s*s;cs=c*s
            X,XY,Y=cc*X+2*cs*XY+ss*Y,cs*(Y-X)+(cc-ss)*XY,ss*X-2*cs*XY+cc*Y
        if not simulate:
            yo=y[k,l].real;yi=y[k,l].imag
        U+=sig*sig;V+=sig*sig
        den=U*V-UV*UV
        if not den>0.:raise ArithmeticError('Nonpositive demodulated innovation covariance')
        i0=V/den;i1=-UV/den;i2=U/den
        # K = P_state,obs @ inv(P_obs,obs+sig^2 I). Only two state rows survive.
        k00=Xu*i0+Xv*i1;k01=Xu*i1+Xv*i2
        k10=Yu*i0+Yv*i1;k11=Yu*i1+Yv*i2
        ru=yo-u;rv=yi-v
        q+=k00*ru+k01*rv;p+=k10*ru+k11*rv
        X-=k00*Xu+k01*Xv
        Y-=k10*Yu+k11*Yv
        XY-=.5*(k00*Yu+k01*Yv+k10*Xu+k11*Xv)
        updates[k,0]=k00;updates[k,1]=k01;updates[k,2]=k10;updates[k,3]=k11
        updates[k,4]=i0;updates[k,5]=i1;updates[k,6]=i2
        updates[k,7]=i0*ru+i1*rv;updates[k,8]=i1*ru+i2*rv

    # Reverse likelihood derivatives. X, XY, Y now denote qq,qp,pp of the
    # NEGATIVE Hessian (the covariance above is no longer needed).
    X=XY=Y=0.
    rq=rp=0.
    total=0.
    for k in range(K-1,-1,-1):
        k00=updates[k,0];k01=updates[k,1]
        k10=updates[k,2];k11=updates[k,3]
        ru=updates[k,7]-k00*rq-k10*rp
        rv=updates[k,8]-k01*rq-k11*rp
        Xu=-X*k00-XY*k10;Yu=-XY*k00-Y*k10
        Xv=-X*k01-XY*k11;Yv=-XY*k01-Y*k11
        U=updates[k,4]-k00*Xu-k10*Yu
        UV=updates[k,5]-k00*Xv-k10*Yv
        V=updates[k,6]-k01*Xv-k11*Yv
        for j in range(S-1,-1,-1):
            c=store[k,j,0];s=store[k,j,1]
            a=store[k,j,4];d=store[k,j,5]
            e=store[k,j,6];f=store[k,j,7]
            mq=store[k,j,2]+a*rq+d*rp+e*ru+f*rv
            j1=s*rq+c*rp
            me=b*j1
            r=C[0,j];t=C[1,j]
            rq,rp=c*rq-s*rp+r*ru+t*rv,g*j1
            weight=w*(.5 if k==0 and j==0 else 1.)
            if l==1:
                total+=terms[k,j,0]*mq+terms[k,j,1]*weight*me
                continue
            if m==1:
                terms[k,j,0]=weight*me;terms[k,j,1]=mq
                continue
            # Smooth variance and same-time Cov(q,eta). q is observed before
            # its own thermal kick, so its prior covariance with eta is zero.
            ha=X*a+XY*d+Xu*e+Xv*f
            hd=XY*a+Y*d+Yu*e+Yv*f
            he=Xu*a+Yu*d+U*e+UV*f
            hf=Xv*a+Yv*d+UV*e+V*f
            var=store[k,j,3]-a*ha-d*hd-e*he-f*hf
            if var < -1.e-9:raise ArithmeticError('Negative smoothed variance')
            var=max(0.,var)
            cv=-b*(s*ha+c*hd)
            if m==2:
                terms[k,j,0]=weight*2.*(me*mq+cv)
                terms[k,j,1]=mq*mq+var
            else:
                terms[k,j,0]=weight*3.*(me*(mq*mq+var)+2.*mq*cv)
                terms[k,j,1]=mq*(mq*mq+3.*var)
            # N <- M.T @ N @ M for the sparse augmented transition M.
            hu=c*Xu-s*Yu;hv=c*Xv-s*Yv
            gu=s*Xu+c*Yu;gv=s*Xv+c*Yv
            xx=c*c*X-2.*c*s*XY+s*s*Y+2.*(r*hu+t*hv)+r*r*U+2.*r*t*UV+t*t*V
            xy=g*(c*s*(X-Y)+(c*c-s*s)*XY+r*gu+t*gv)
            yy=g*g*(s*s*X+2.*s*c*XY+c*c*Y)
            Xu=hu+r*U+t*UV;Xv=hv+r*UV+t*V
            Yu=g*gu;Yv=g*gv
            X=xx;XY=xy;Y=yy
    return total

@njit
def _all(q,p,F,gam,det,nu,sig,eta,clk,err,y,m,tau,C):
    n,K=clk.shape[:2]
    h=(tau/K)/S
    store=np.empty((K,S,8))
    updates=np.empty((K,9))
    terms=np.empty((K,S,2))
    score=np.empty(n)
    for i in range(n):
        for l in range(2):
            out=_filter(q[i,l],p[i,l],F[i,l],gam[i,l],det[i,l],nu[i,l],sig[i,l],
                        eta[i],clk[i],err[i],y[i],l,m,h,C[l],store,updates,terms)
            if l:score[i]=out
    return score

def _compute(data,m,tau,y):
    if len(data)!=10 or m not in (1,2,3) or not np.isfinite(tau) or tau<=0:
        raise ValueError('Expected period_core.draws, m in {1,2,3} and tau>0')
    clk=np.asarray(data[8],dtype=float)
    if clk.ndim!=4 or clk.shape[-2:]!=(2,S) or min(clk.shape[:2])<1:
        raise ValueError('Expected clocks [n,K,2,S]')
    n,K=clk.shape[:2]
    static=[np.asarray(x,dtype=float) for x in data[:7]]
    if any(x.shape!=(n,2) or not np.isfinite(x).all() for x in static):
        raise ValueError('Expected finite static parameters [n,2]')
    if any(np.min(static[i])<=0 for i in (2,3,6)):
        raise ValueError('Positive temperature, damping and sensor std required')
    if y is None:
        eta=np.asarray(data[7],dtype=float)
        err=np.asarray(data[9],dtype=float)
        if eta.shape!=clk.shape or err.shape!=(n,K,2,2):raise ValueError('Incompatible simulation draws')
        y=np.empty((n,0,2),complex)
    else:
        y=np.asarray(y,dtype=complex,order='C')
        if y.shape!=(n,K,2) or not np.isfinite(y).all():raise ValueError('Expected complex observations [n,K,2]')
        # Never consult the supplied thermal or sensor noise if data are observed.
        eta=np.empty((n,0,2,S));err=np.empty((n,0,2,2))
    out=_all(*static,eta,clk,err,y,int(m),float(tau),quadrature(m))
    if not np.isfinite(out).all():raise ArithmeticError('Nonfinite smoothed labels')
    return out

def labels(data,m,tau=TAU):
    """Reconstruct free observations from the period_core tuple and smooth H."""
    return _compute(data,m,tau,None)

def from_observations(data,m,y,tau=TAU):
    """Smooth given Y. Entries 7 and 9 (thermal and sensor noises) may be None."""
    return _compute(data,m,tau,y)
