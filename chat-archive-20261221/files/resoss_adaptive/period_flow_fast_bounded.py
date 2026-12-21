"""Fused bounded-force score with every period's clock coefficient in one pass.

The thermal and clock controls use the same empty Gaussian geometry as
period_flow_kernel. Products with the transport field are contracted before
smoothing. No separate posterior fields or duplicated physical replay.
"""
from common import np
from numba import njit
from math import cos,sin,exp,sqrt,pi
from period_core import S,TAU,quadrature
from period_bounded import derivatives
from period_global_shift import _phi,_pull
from period_shift import mask,direction,smooth

@njit
def _path(q0,p0,g,b,det,nu,sig,xi,clock,err,m,h,t,C,y,work):
    x=q0.copy();p=p0.copy()
    K=xi.shape[0]
    omega=np.array([2*pi/S+h*det[0],2*pi*m/S+h*det[1]])
    raw=peak=0.
    for k in range(K):
        for l in range(2):y[k,l]=sig[l]*complex(err[k,l,0],err[k,l,1])
        for j in range(S):
            F=derivatives(x[0],x[1],m)
            half=.5 if k==0 and j==0 else 1.
            a=-h*half*g[0]/b[0];d=-h*half*g[1]/b[1]
            e=xi[k,0,j];f=xi[k,1,j]
            w=work[0,k,j];r=work[1,k,j]
            w[4]=a*F[0];r[4]=d*F[1]
            w[5]=a*e*F[2]+d*f*F[3]
            r[5]=a*e*F[3]+d*f*F[4]
            w[6]=a*F[2];r[6]=d*F[4]
            raw+=w[4]*e+r[4]*f
            peak=max(peak,abs(x[0]),abs(x[1]))
            for l in range(2):
                z=work[l,k,j]
                y[k,l]+=complex(C[l,0,j],C[l,1,j])*x[l]
                ang=omega[l]+sqrt(h)*nu[l]*clock[k,l,j]
                c=cos(ang);s=sin(ang)
                v=g[l]*p[l]+b[l]*(xi[k,l,j]+t*(a if l==0 else d)*F[l])
                x[l],p[l]=c*x[l]+s*v,c*v-s*x[l]
                z[0]=c;z[1]=s;z[2]=x[l];z[3]=p[l]
    return raw,peak

@njit
def _observe(z,y,sigma,u):
    a=z[11]+sigma*sigma;b=z[12];c=z[13]+sigma*sigma
    det=a*c-b*b
    if not det>0.:raise ArithmeticError('Nonpositive innovation covariance')
    i=c/det;j=-b/det;k=a/det
    r=y.real-z[2];t=y.imag-z[3]
    x=z[7];p=z[8];w=z[9];v=z[10]
    h=x*i+w*j;d=x*j+w*k
    f=p*i+v*j;g=p*j+v*k
    z[0]+=h*r+d*t;z[1]+=f*r+g*t
    z[4]-=h*x+d*w;z[5]-=.5*(h*p+d*v+f*x+g*w);z[6]-=f*p+g*v
    z[2]=0.;z[3]=0.
    for o in range(7,14):z[o]=0.
    u[0]=h;u[1]=d;u[2]=f;u[3]=g
    u[4]=i;u[5]=j;u[6]=k
    u[7]=i*r+j*t;u[8]=j*r+k*t

@njit
def _back(z,u):
    z[2]=u[7]-u[0]*z[0]-u[2]*z[1]
    z[3]=u[8]-u[1]*z[0]-u[3]*z[1]
    z[7]=-z[4]*u[0]-z[5]*u[2];z[8]=-z[5]*u[0]-z[6]*u[2]
    z[9]=-z[4]*u[1]-z[5]*u[3];z[10]=-z[5]*u[1]-z[6]*u[3]
    z[11]=u[4]-u[0]*z[7]-u[2]*z[8]
    z[12]=u[5]-u[0]*z[9]-u[2]*z[10]
    z[13]=u[6]-u[1]*z[9]-u[3]*z[10]

@njit
def _mode(q,p,g,b,sig,scale,l,C,work,y,t,coeff,buf,up):
    # Per microstep: cos, sin, q+, p+, d, adj, diag(force derivative),
    # d+Q.T adj (later its projection), and the two likelihood adjoints.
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
            term+=tr-r*mp+h*mq-t*(a*u[3]-p*u[2])
            # z_force = d + Q.T adj
            value=s*a+c*p
            u[7]=u[4]+b*value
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
            heat+=t*u[4]*(u[7]-u[4])
            x,p=c*x-s*p+C[0,j]*r+C[1,j]*h,g*v
        coeff[k,l]+=t*term
    # u[7] is now the thermal part of w=Pi z_force.
    x=p=0.
    for k in range(K):
        term=0.
        for j in range(S):
            u=work[k,j];c=u[0];s=u[1]
            v=g*p+b*u[7]
            x,p=c*x+s*v,c*v-s*x
            term+=u[8]*p-u[9]*x
        coeff[k,l]=scale*(coeff[k,l]-t*term)
    return heat

@njit
def _all(q0,p0,F,gam,det,nu,sig,xi,clock,err,m,tau,t,C,shared):
    n,K=clock.shape[:2];h=tau/(K*S)
    raw=np.empty(n);heat=np.empty(n);peak=np.empty(n)
    y=np.empty((n,K,2),np.complex128);coef=np.empty((n,K,2))
    work=np.empty((2,K,S,10));buf=np.empty((K,S,9));up=np.empty((K,9))
    g=np.empty(2);b=np.empty(2)
    for i in range(n):
        for l in range(2):
            g[l]=exp(-2*gam[i,l]*h);b[l]=sqrt(F[i,l]*(1.-g[l]*g[l]))
            if not b[l]>0.:raise ArithmeticError('Vanishing thermal noise')
        raw[i],peak[i]=_path(q0[i],p0[i],g,b,det[i],nu[i],sig[i],xi[i],clock[i],err[i],
                             m,h,t[i],C,y[i],work)
        z=0.
        for l in range(2):
            z+=_mode(q0[i,l],p0[i,l],g[l],b[l],sig[i,l],sqrt(h)*nu[i,l],l,C[l],
                         work[l],y[i],t[i],coef[i],buf,up)
            if l==0 or not shared[i]:
                for k in range(K):
                    a=0.
                    for j in range(S):a+=clock[i,k,l,j]
                    coef[i,k,l]+=a
        heat[i]=z
    return y,raw,heat,coef,peak

def parts(data,m,theta,tau=TAU):
    """Return Y, raw, force, clock_basis[n,K,2], max(abs(q)).

    For a periodic standard clock direction V[n,K,2] independent of the
    realized clocks at fixed Y and static parameters, clock correction is
    sum(clock_basis * V, axis=(1,2)). V must coincide across shared modes.
    The common clock's prior is included only in the first column.
    """
    if len(data)!=10 or m not in (1,2,3) or not np.isfinite(tau) or tau<=0:
        raise ValueError('Expected period_core.draws, m in {1,2,3}, tau>0')
    d=tuple(np.ascontiguousarray(v,dtype=float) for v in data)
    if d[7].ndim!=4:raise ValueError('Expected thermal draws [n,K,2,S]')
    n,K=d[7].shape[:2]
    shapes=[(n,2)]*7+[(n,K,2,S)]*2+[(n,K,2,2)]
    if min(n,K)<1 or any(x.shape!=s or not np.isfinite(x).all() for x,s in zip(d,shapes)):
        raise ValueError('Invalid draw shapes or values')
    if any(np.min(d[i])<=0 for i in (2,3,6)):raise ValueError('Nonpositive variances or damping')
    t=np.array(np.broadcast_to(theta,(n,)),dtype=float,copy=True)
    if not np.isfinite(t).all():raise ValueError('Nonfinite theta')
    out=_all(*d,int(m),float(tau),t,quadrature(m),mask(d))
    if any(not np.isfinite(x).all() for x in out):raise ArithmeticError('Nonfinite force output')
    return out

def labels(data,m,theta,tau=TAU):
    """Exact counterpart to period_bounded.labels with fused simulation."""
    y,raw,heat,coef,peak=parts(data,m,theta,tau)
    v=direction(smooth(data,y,tau),data,m,tau)[...,0]
    clock=np.einsum('nkl,nkl->n',coef,v)
    return y,dict(path=raw,force=heat,clock=raw+clock,force_clock=heat+clock),peak
