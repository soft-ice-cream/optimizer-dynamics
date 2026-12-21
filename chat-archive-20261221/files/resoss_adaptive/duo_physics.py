"""Two independent physical gains. Adapted from period_flow_fast_bounded and
period_tangent_bound. Each thermal source has its own parameter, while the
adjoint contracts both forces with the actual vector of coupling constants.
"""
from common import np
from numba import njit
from math import cos,sin,exp,sqrt,pi
from period_core import S,TAU,quadrature,draws
from period_bounded import derivatives,RADIUS
from period_flow_fast_bounded import _observe,_back,_pull,_phi
from period_shift import mask,smooth
@njit
def _path(q0,p0,g,b,det,nu,sig,xi,clock,err,m,h,t,C,y,work,raw,en):
    x=q0.copy();p=p0.copy()
    K=xi.shape[0]
    omega=np.array([2*pi/S+h*det[0],2*pi*m/S+h*det[1]])
    peak=0.
    for k in range(K):
        for l in range(2):y[k,l]=sig[l]*complex(err[k,l,0],err[k,l,1])
        for j in range(S):
            F=derivatives(x[0],x[1],m)
            half=.5 if k==0 and j==0 else 1.
            a=-h*half*g[0]/b[0];d=-h*half*g[1]/b[1]
            e=xi[k,0,j];f=xi[k,1,j]
            w=work[0,k,j];r=work[1,k,j]
            w[4]=a*F[0];r[4]=d*F[1]
            w[5]=t[0]*a*e*F[2]+t[1]*d*f*F[3]
            r[5]=t[0]*a*e*F[3]+t[1]*d*f*F[4]
            w[6]=a*F[2];r[6]=d*F[4]
            raw[0]+=w[4]*e;raw[1]+=r[4]*f
            en[0]+=w[4]*w[4];en[1]+=r[4]*r[4]
            peak=max(peak,abs(x[0]),abs(x[1]))
            for l in range(2):
                z=work[l,k,j]
                y[k,l]+=complex(C[l,0,j],C[l,1,j])*x[l]
                ang=omega[l]+sqrt(h)*nu[l]*clock[k,l,j]
                c=cos(ang);s=sin(ang)
                v=g[l]*p[l]+b[l]*(xi[k,l,j]+t[l]*(a if l==0 else d)*F[l])
                x[l],p[l]=c*x[l]+s*v,c*v-s*x[l]
                z[0]=c;z[1]=s;z[2]=x[l];z[3]=p[l]
    return peak

@njit
def _mode(q,p,g,b,sig,scale,l,C,work,y,t,coeff,buf,up):
    # Per microstep: cos, sin, q+, p+, d, adj, diag(force derivative),
    # t*d+Q.T adj (later its projection), and the two likelihood adjoints.
    K=work.shape[0]
    z=np.zeros(14);z[0]=q;z[1]=p
    for k in range(K):
        for j in range(S):
            u=work[k,j]
            _phi(z,u[0],u[1],g,C[0,j],C[1,j],b*b)
            x=buf[k,j]
            x[0]=z[0];x[1]=z[1]
            for a in range(2,9):x[a]=z[a+2]
        _observe(z,y[k,l],sig,up[k])
    z.fill(0.)
    a=p=heat=0.
    for k in range(K-1,-1,-1):
        _back(z,up[k])
        term=0.
        for j in range(S-1,-1,-1):
            u=work[k,j];c=u[0];s=u[1]
            x=buf[k,j]
            # x[2:] stores the leading two rows of posterior-free P+.
            xx=x[2];xy=x[3];yy=x[4];xu=x[5];yu=x[6];xv=x[7];yv=x[8]
            P0=c*xx-s*xy;P1=c*xy-s*yy;P2=c*xu-s*yu;P3=c*xv-s*yv
            A=z[4]*P0+z[5]*P1+z[7]*P2+z[9]*P3
            B=z[5]*P0+z[6]*P1+z[8]*P2+z[10]*P3
            cv=-b*(s*A+c*B)
            r=z[0];h=z[1]
            heat+=u[4]*b*(s*r+c*h)+u[6]*cv
            u[8]=r;u[9]=h
            # Angular derivative ell = r.T J (mean+P r) - trace(N J P).
            mq=x[0]+xx*r+xy*h+xu*z[2]+xv*z[3]
            mp=x[1]+xy*r+yy*h+yu*z[2]+yv*z[3]
            tr=(z[4]-z[6])*xy+z[5]*(yy-xx)+z[7]*yu-z[8]*xu+z[9]*yv-z[10]*xv
            term+=tr-r*mp+h*mq-(a*u[3]-p*u[2])
            # z_force = t*d + Q.T adj
            value=s*a+c*p
            u[7]=t*u[4]+b*value
            a,p=c*a-s*p+u[5],g*value
            _pull(z,c,s,g,C[0,j],C[1,j],True)
        coeff[k,l]=term
    # Predict A z_force. The difference state absorbs Kalman predictions.
    x=p=0.
    for k in range(K):
        r=h=0.
        for j in range(S):
            u=work[k,j];c=u[0];s=u[1]
            r+=C[0,j]*x;h+=C[1,j]*x
            v=g*p+b*u[7]
            x,p=c*x+s*v,c*v-s*x
        z1=up[k]
        z1[7]=z1[4]*r+z1[5]*h;z1[8]=z1[5]*r+z1[6]*h
        x-=z1[0]*r+z1[1]*h;p-=z1[2]*r+z1[3]*h
    x=p=0.
    for k in range(K-1,-1,-1):
        z1=up[k]
        r=z1[7]-z1[0]*x-z1[2]*p;h=z1[8]-z1[1]*x-z1[3]*p
        term=0.
        for j in range(S-1,-1,-1):
            u=work[k,j];c=u[0];s=u[1]
            term+=x*u[3]-p*u[2]
            v=s*x+c*p
            u[7]-=b*v
            heat+=u[4]*(u[7]-t*u[4])
            x,p=c*x-s*p+C[0,j]*r+C[1,j]*h,g*v
        coeff[k,l]+=term
    # u[7] is now the thermal part of w=Pi z_force.
    x=p=0.
    for k in range(K):
        term=0.
        for j in range(S):
            u=work[k,j];c=u[0];s=u[1]
            v=g*p+b*u[7]
            x,p=c*x+s*v,c*v-s*x
            term+=u[8]*p-u[9]*x
        coeff[k,l]=scale*(coeff[k,l]-term)
    return heat

@njit
def _all(q0,p0,F,gam,det,nu,sig,xi,clock,err,m,tau,t,C,shared,fast):
    n,K=clock.shape[:2];h=tau/(K*S)
    raw=np.zeros((n,2));heat=np.zeros((n,2));en=np.zeros((n,2));peak=np.empty(n)
    y=np.empty((n,K,2),np.complex128);coef=np.zeros((n,K,2))
    work=np.empty((2,K,S,10));buf=np.empty((K,S,9));up=np.empty((K,9))
    g=np.empty(2);b=np.empty(2)
    for i in range(n):
        for l in range(2):
            g[l]=exp(-2*gam[i,l]*h);b[l]=sqrt(F[i,l]*(1.-g[l]*g[l]))
            if not b[l]>0.:raise ArithmeticError('Vanishing thermal noise')
        peak[i]=_path(q0[i],p0[i],g,b,det[i],nu[i],sig[i],xi[i],clock[i],err[i],
                             m,h,t[i],C,y[i],work,raw[i],en[i])
        if fast:continue
        for l in range(2):
            heat[i,l]=_mode(q0[i,l],p0[i,l],g[l],b[l],sig[i,l],sqrt(h)*nu[i,l],l,C[l],
                         work[l],y[i],t[i,l],coef[i],buf,up)
            if l==0 or not shared[i]:
                for k in range(K):
                    a=0.
                    for j in range(S):a+=clock[i,k,l,j]
                    coef[i,k,l]+=a
    return y,raw,heat,coef,peak,en

@njit
def _discrete(z,m,F,gamma,nu,shared,h):
    n,K=z.shape[:2]
    res=np.zeros((n,K,2,2))
    num=np.empty(2);den=np.empty(2)
    for i in range(n):
        for k in range(K):
            x=z[i,k,0];y=z[i,k,1]
            if sqrt(2.)*max(abs(x),abs(y))<=RADIUS:
                r=1j*2.**(-.5*(m+1))
                r0=r*m*x.conjugate()**(m-1)*y
                r1=r*x**m
            else:
                r0=0.j;r1=0.j
                for j in range(S):
                    a=2.*pi*j/S
                    v0=complex(cos(a),sin(a));v1=complex(cos(m*a),sin(m*a))
                    f=derivatives(sqrt(2.)*(v0*x).real,sqrt(2.)*(v1*y).real,m)
                    r0+=v0.conjugate()*f[0]
                    r1+=v1.conjugate()*f[1]
                r0*=1j/(sqrt(2.)*S);r1*=1j/(sqrt(2.)*S)
            for l in range(2):
                A=1j*nu[i,l]*z[i,k,l]
                D=F[i,l]*gamma[i,l]
                num[l]=((r1 if l else r0)*A.conjugate()).real/D
                den[l]=(A*A.conjugate()).real/D
            if shared[i]:
                for l in range(2):
                    a=sqrt(h)*num[l]/(1.+den[0]+den[1])
                    res[i,k,0,l]=a;res[i,k,1,l]=a
            else:
                for l in range(2):res[i,k,l,l]=sqrt(h)*num[l]/(1.+den[l])
    return res



def velocity(data,m,y,tau=TAU):
    return _discrete(smooth(data,y,tau),m,data[2],data[3],data[5],mask(data),tau/(S*y.shape[1]))
def labels(data,m,t,tau=TAU,fast=False,blind=False):
    if blind:
        from efficiency_audit_tail import zero_tail
        if fast:raise ValueError('Path integration uses all innovations')
        data=zero_tail(data)
    if m not in (1,2,3)or tau<=0. or not np.isfinite(tau):raise ValueError('Invalid frequency or time')
    n=len(data[0])
    t=np.broadcast_to(t,(n,2)).astype(float).copy()
    if not np.isfinite(t).all():raise ValueError('Parameters must be finite')
    if any(np.min(data[k])<=0. for k in (2,3,6)):raise ValueError('All scales must be positive')
    y,raw,heat,basis,peak,energy=_all(*data,m,tau,t,quadrature(m),mask(data),fast)
    if not all(np.isfinite(v).all()for v in [y,raw,heat,basis,peak,energy]):raise ArithmeticError('Bad physical simulation')
    labs=dict(path=raw,energy=energy,peak=peak)
    if not fast:
        v=velocity(data,m,y,tau)
        clock=np.einsum('nkl,nkli->ni',basis,v)
        labs.update(heat=heat,clock=clock,fc=heat+clock)
    return y,labs
