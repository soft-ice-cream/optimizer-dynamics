"""Exact first and second full-window labels for period_core's conditional Gaussian model.

labels(data,m,tau) -> [n,2], conditional means of H and H**2-D, respectively.
from_observations(data,m,y,tau) needs no thermal/sensor draws in data[7], data[9].
Independent modes conditional on both clock paths; fixed m in (1,2,3).
"""
from common import np
from period_core import TAU,S,quadrature
from numba import njit
from math import cos,sin,pi,sqrt,exp,factorial
from itertools import combinations_with_replacement,product
from functools import lru_cache

@njit
def _reverse(M,r,N,tmp,z):
    # Pull backward likelihood derivatives through a linear mean update.
    for a in range(4):
        t=0.
        for b in range(4):t+=M[b,a]*r[b]
        z[a]=t
        for b in range(4):
            t=0.
            for c in range(4):t+=N[a,c]*M[c,b]
            tmp[a,b]=t
    for a in range(4):
        r[a]=z[a]
        for b in range(a+1):
            t=0.
            for c in range(4):t+=M[c,a]*tmp[c,b]
            N[a,b]=t;N[b,a]=t

@njit
def _channel(q,p,F,gam,det,nu,sig,eta,clock,err,y,l,m,h,B,mats,upd,arms,mom,forecast):
    K=clock.shape[0]
    simulate=len(y)==0
    g=exp(-2.*gam*h);b=sqrt(F*(1.-g*g))
    angle=2.*pi*(1 if l==0 else m)/S+h*det
    scale=sqrt(h)*nu
    qt=q;pt=p
    X=XY=Y=0.
    for k in range(K):
        u=v=0.
        Xu=Yu=Xv=Yv=U=UV=V=0.
        yo=yi=0.
        if simulate:
            yo=sig*err[k,l,0];yi=sig*err[k,l,1]
        for j in range(S):
            t=k*S+j
            a=angle+scale*clock[k,l,j]
            c=cos(a);s=sin(a)
            r=B[0,j];d=B[1,j]
            if simulate:
                yo+=r*qt;yi+=d*qt
                pt=g*pt+b*eta[k,l,j]
                qt,pt=c*qt+s*pt,c*pt-s*qt
            # M maps the four pre-kick coordinates into the next prediction.
            M=mats[t,l]
            M[0,0]=c;M[0,1]=g*s;M[1,0]=-s;M[1,1]=g*c
            M[2,0]=r;M[2,2]=1.;M[3,0]=d;M[3,3]=1.
            mom[t,l,0]=q;mom[t,l,2]=X
            # A = columns M P e_q and b_eta. Stored transposed.
            arm=arms[t,l]
            arm[0,0]=c*X+s*g*XY;arm[0,1]=c*g*XY-s*X
            arm[0,2]=Xu+r*X;arm[0,3]=Xv+d*X
            arm[1,0]=s*b;arm[1,1]=c*b
            arm[1,2]=0.;arm[1,3]=0.
            u+=r*q;v+=d*q
            q,p=c*q+s*g*p,c*g*p-s*q
            U+=2.*r*Xu+r*r*X
            V+=2.*d*Xv+d*d*X
            UV+=r*Xv+d*Xu+r*d*X
            a=Xu+r*X;f=g*(Yu+r*XY)
            Xu,Yu=c*a+s*f,c*f-s*a
            a=Xv+d*X;f=g*(Yv+d*XY)
            Xv,Yv=c*a+s*f,c*f-s*a
            Y=Y*g*g+b*b;XY*=g
            cc=c*c;ss=s*s;cs=c*s
            X,XY,Y=cc*X+2*cs*XY+ss*Y,cs*(Y-X)+(cc-ss)*XY,ss*X-2*cs*XY+cc*Y
        if not simulate:
            yo=y[k,l].real;yi=y[k,l].imag
        U+=sig*sig;V+=sig*sig
        den=U*V-UV*UV
        if not den>0.:raise ArithmeticError('Nonpositive demodulated innovation covariance')
        i0=V/den;i1=-UV/den;i2=U/den
        k00=Xu*i0+Xv*i1;k01=Xu*i1+Xv*i2
        k10=Yu*i0+Yv*i1;k11=Yu*i1+Yv*i2
        ru=yo-u;rv=yi-v
        q+=k00*ru+k01*rv;p+=k10*ru+k11*rv
        X-=k00*Xu+k01*Xv;Y-=k10*Yu+k11*Yv
        XY-=.5*(k00*Yu+k01*Yv+k10*Xu+k11*Xv)
        T=upd[k,l]
        T[0,0]=1.;T[0,2]=-k00;T[0,3]=-k01
        T[1,1]=1.;T[1,2]=-k10;T[1,3]=-k11
        forecast[k,0]=i0;forecast[k,1]=i1;forecast[k,2]=i2
        forecast[k,3]=i0*ru+i1*rv;forecast[k,4]=i1*ru+i2*rv
    rvec=np.zeros(4);N=np.zeros((4,4))
    tmp=np.empty((4,4));z=np.empty(4);cross=np.empty((2,4))
    for k in range(K-1,-1,-1):
        _reverse(upd[k,l],rvec,N,tmp,z)
        N[2,2]+=forecast[k,0];N[2,3]+=forecast[k,1]
        N[3,2]+=forecast[k,1];N[3,3]+=forecast[k,2]
        rvec[2]+=forecast[k,3];rvec[3]+=forecast[k,4]
        for j in range(S-1,-1,-1):
            t=k*S+j
            M=mats[t,l];arm=arms[t,l]
            # R rows = [e_q^T;0] - A^T N M. Smooth moments and
            # the factors for every cross-time covariance use the same N.
            for a in range(2):
                v0=0.
                for d in range(4):
                    v0+=arm[a,d]*rvec[d]
                    val=0.
                    for c0 in range(4):val+=arm[a,c0]*N[c0,d]
                    cross[a,d]=val
                if a==0:mom[t,l,0]+=v0
                else:mom[t,l,1]=v0
                for d in range(4):
                    val=1. if a==0 and d==0 else 0.
                    for c0 in range(4):val-=cross[a,c0]*M[c0,d]
                    arm[2+a,d]=val
            vq=mom[t,l,2];ve=1.;cv=0.
            for d in range(4):
                vq-=cross[0,d]*arm[0,d]
                cv-=cross[0,d]*arm[1,d]
                ve-=cross[1,d]*arm[1,d]
            if min(vq,ve)<-1.e-9:raise ArithmeticError('Negative smoothed variance')
            mom[t,l,2]=max(0.,vq);mom[t,l,3]=cv;mom[t,l,4]=max(0.,ve)
            _reverse(M,rvec,N,tmp,z)
    return -h*g/b

@lru_cache(None)
def _plans(m):
    # A homogeneous polynomial in four first-mode coordinates, appending
    # a constant index 4 so that every entry has three factors.
    basis=[p for r in range(m+1) for p in combinations_with_replacement(range(4),r)]
    ids={key:i for i,key in enumerate(basis)}
    terms=np.array([(len(p),*(p+(4,)*(3-len(p)))) for p in basis],dtype=np.int64)
    inv=np.array([1./np.prod([factorial(p.count(a)) for a in range(4)]) for p in basis])
    def schedule(rows):
        # Compile sparse polynomial substitution F(Mx) into product terms.
        # Flattened matrix index 16 represents the constant 1.
        slots={}
        for src,p in enumerate(basis):
            for q in product(*(rows[i] for i in p)):
                idx=tuple(sorted(4*i+j for i,j in zip(p,q)))+(16,)*(3-len(p))
                key=(src,ids[tuple(sorted(q))],*idx)
                slots[key]=slots.get(key,0)+1
        return np.array([(*k,v) for k,v in slots.items()],dtype=np.int64)
    return terms,inv,schedule(((0,1),(0,1),(0,2),(0,3))),schedule(((0,2,3),(1,2,3),(),()))

@njit
def _pull(F,H,D,M,P,plan,tmp):
    # F[a,:] are the coefficients of the first-mode monomial a,
    # affine in second-mode coordinates [1,y_0,...,y_3].
    n=len(F)
    for a in range(n):
        h0=F[a,1];h1=F[a,2];h2=F[a,3];h3=F[a,4]
        for j in range(4):
            F[a,j+1]=P[0,j]*h0+P[1,j]*h1+P[2,j]*h2+P[3,j]*h3
        for j in range(5):H[a,j]=0.
    for j in range(4):
        for k in range(4):tmp[4*j+k]=M[j,k]
    tmp[16]=1.
    for row in range(len(plan)):
        src=plan[row,0];dst=plan[row,1]
        v=tmp[plan[row,2]]*tmp[plan[row,3]]*tmp[plan[row,4]]*plan[row,5]
        if v!=0.:
            for j in range(5):H[dst,j]+=v*F[src,j]
    if D:
        for i in range(n):
            for j in range(5):F[i,j]=H[i,j]

@njit
def _fold(m,f,g,obs,arms,M,F,H,idx,inv,plan,tmp,v,wx,wy,mm):
    # h = f*q^(m-1) xi*z + g*q^m eta.  The two mode pairs
    # (q,xi) and (z,eta) are conditionally independent.
    q=obs[0,0];xi=obs[0,1];vq=obs[0,2];cv=obs[0,3];vx=obs[0,4]
    z=obs[1,0];et=obs[1,1];vz=obs[1,2];cz=obs[1,3];ve=obs[1,4]
    mm[0]=1.;mm[1]=q
    for r in range(2,2*m+1):mm[r]=q*mm[r-1]+(r-1)*vq*mm[r-2]
    n=2*m-2
    a=(xi*xi+vx-1.)*mm[n]
    if n>0:a+=2*n*xi*cv*mm[n-1]
    if n>1:a+=n*(n-1)*cv*cv*mm[n-2]
    b=xi*mm[2*m-1]+(2*m-1)*cv*mm[2*m-2]
    diag=f*f*a*(z*z+vz)+g*g*mm[2*m]*(et*et+ve-1.)+2.*f*g*b*(z*et+cz)

    # Write the expected derivatives of the score, once on a prior tilt
    # (A_i) and once on a perturbation of the filter mean (R_i).
    fact=1.
    for r in range(m+1):
        p=m-r
        # (m)_r times the corresponding q moments.
        a=0.;b=0.
        if p>0:
            a=xi*mm[p-1]
            if p>1:a+=(p-1)*cv*mm[p-2]
            a*=f*(fact*p/m)
        if r>0:b=f*(fact/m)*mm[p]
        c=g*fact*mm[p]
        wx[r,0]=a*z+c*et;wy[r,0]=b*z
        for k in range(4):
            wx[r,1+k]=a*arms[1,0,k]+c*arms[1,1,k]
            wy[r,1+k]=b*arms[1,0,k]
            wx[r,5+k]=a*arms[1,2,k]+c*arms[1,3,k]
            wy[r,5+k]=b*arms[1,2,k]
        fact*=p
    for k in range(4):
        for r in range(4):v[r,k]=arms[0,r,k]
    # Contract all cross-time pairs whose earlier end is the current step.
    pair=0.
    for t in range(len(idx)):
        r=idx[t,0];i=idx[t,1];j=idx[t,2];k=idx[t,3]
        p=v[0,i]*v[0,j]*v[0,k]
        q0=v[1,i]*v[0,j]*v[0,k]+v[0,i]*(v[1,j]*v[0,k]+v[0,j]*v[1,k])
        for a0 in range(5):pair+=F[t,a0]*(wx[r,a0]*p+wy[r,a0]*q0)
    # Backpropagate all future terms through this step, then add the local one.
    _pull(F,H,False,M[0],M[1],plan,tmp)
    for t in range(len(idx)):
        r=idx[t,0];i=idx[t,1];j=idx[t,2];k=idx[t,3]
        p=v[2,i]*v[2,j]*v[2,k]*inv[t]
        q0=(v[3,i]*v[2,j]*v[2,k]+v[2,i]*(v[3,j]*v[2,k]+v[2,j]*v[3,k]))*inv[t]
        F[t,0]=H[t,0]+wx[r,0]*p+wy[r,0]*q0
        for a0 in range(1,5):
            F[t,a0]=H[t,a0]+wx[r,a0+4]*p+wy[r,a0+4]*q0
    return diag+2.*pair

@njit
def _all(q,p,F0,gam,det,nu,sig,eta,clk,err,y,m,tau,C,idx,inv,plan,reset):
    n,K=clk.shape[:2]
    h=(tau/K)/S
    L=K*S
    # All storage outside the per-record loop is reused.
    mats=np.zeros((L,2,4,4));upd=np.zeros((K,2,4,4))
    arms=np.empty((L,2,4,4));mom=np.empty((L,2,5));forecast=np.empty((K,5))
    out=np.empty((n,2));weight=np.empty(2)
    F=np.empty((len(idx),5));H=np.empty_like(F)
    tmp=np.empty(17);v=np.empty((4,5))
    v[0,4]=1.;v[1,4]=0.;v[2,4]=1.;v[3,4]=0.
    wx=np.empty((4,9));wy=np.empty_like(wx);mm=np.empty(7)
    for i in range(n):
        for l in range(2):
            weight[l]=_channel(q[i,l],p[i,l],F0[i,l],gam[i,l],det[i,l],nu[i,l],sig[i,l],
                        eta[i],clk[i],err[i],y[i],l,m,h,C[l],mats,upd,arms,mom,forecast)
        F.fill(0.)
        second=0.
        for k in range(K-1,-1,-1):
            _pull(F,H,True,upd[k,0],upd[k,1],reset,tmp)
            for j in range(S-1,-1,-1):
                t=k*S+j
                half=.5 if t==0 else 1.
                second+=_fold(m,m*weight[0]*half,weight[1]*half,mom[t],arms[t],mats[t],
                              F,H,idx,inv,plan,tmp,v,wx,wy,mm)
        out[i,0]=F[0,0];out[i,1]=second
    return out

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
        eta=np.empty((n,0,2,S));err=np.empty((n,0,2,2))
    m=int(m)
    out=_all(*static,eta,clk,err,y,m,float(tau),quadrature(m),*_plans(m))
    if not np.isfinite(out).all():raise ArithmeticError('Nonfinite smoothed labels')
    return out

def labels(data,m,tau=TAU):
    """Reconstruct the free observations. Output [n,2] with E[H], E[H²-D] given all Y."""
    return _compute(data,m,tau,None)

def from_observations(data,m,y,tau=TAU):
    """Given complex Y, entries 7 and 9 in the draws tuple may be None."""
    return _compute(data,m,tau,y)
