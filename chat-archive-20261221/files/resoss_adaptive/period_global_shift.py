"""Analytic clock-direction derivatives of the full-window likelihood and H.

Holding y and the direction fixed, use c(t) = c + t * direction in standard
clock-noise coordinates (not angle units).  Return [d log p0, d² log p0, d E H].
No clock prior, shift sign, finite differences, or thermal labels in production.
"""
from common import np
from period_core import TAU,S,quadrature
from numba import njit
from math import cos,sin,pi,sqrt,exp

# Every row contains four means and ten symmetric covariance entries:
# q,p,u,v, X,XY,Y,Xu,Yu,Xv,Yv,U,UV,V.  u and v are accumulated real and
# imaginary demodulates.  The three rows are value, derivative, second derivative.
@njit
def _phi(z,c,s,g,r,t,b2):
    q=z[0];p=z[1]
    X=z[4];XY=z[5];Y=z[6]
    Xu=z[7];Yu=z[8];Xv=z[9];Yv=z[10]
    z[2]+=r*q;z[3]+=t*q
    z[0]=c*q+s*g*p;z[1]=c*g*p-s*q
    z[11]+=2*r*Xu+r*r*X
    z[12]+=r*Xv+t*Xu+r*t*X
    z[13]+=2*t*Xv+t*t*X
    a=Xu+r*X;d=g*(Yu+r*XY)
    z[7]=c*a+s*d;z[8]=c*d-s*a
    a=Xv+t*X;d=g*(Yv+t*XY)
    z[9]=c*a+s*d;z[10]=c*d-s*a
    Y=g*g*Y+b2;XY*=g
    cc=c*c;ss=s*s;cs=c*s
    z[4]=cc*X+2*cs*XY+ss*Y
    z[5]=cs*(Y-X)+(cc-ss)*XY
    z[6]=ss*X-2*cs*XY+cc*Y

@njit
def _rotate(dst,src,w):
    # Tangent of exp(t*w*J) m, exp(t*w*J) P exp(t*w*J)^T.
    dst[0]+=w*src[1];dst[1]-=w*src[0]
    dst[4]+=2.*w*src[5];dst[5]+=w*(src[6]-src[4]);dst[6]-=2.*w*src[5]
    dst[7]+=w*src[8];dst[8]-=w*src[7]
    dst[9]+=w*src[10];dst[10]-=w*src[9]

@njit
def _rotate2(dst,src,w2):
    dst[0]-=w2*src[0];dst[1]-=w2*src[1]
    dst[4]+=2.*w2*(src[6]-src[4]);dst[5]-=4.*w2*src[5];dst[6]+=2.*w2*(src[4]-src[6])
    for j in range(7,11):dst[j]-=w2*src[j]

@njit
def _save(z,buf,a,c,s,g,r,t):
    # Projected column M P e_q excluding the derivative of the rotation.
    # The rotation derivative is applied to the backward variables instead.
    X=z[4];XY=z[5]
    buf[a]=z[0];buf[a+1]=X
    buf[a+2]=c*X+s*g*XY;buf[a+3]=c*g*XY-s*X
    buf[a+4]=z[7]+r*X;buf[a+5]=z[9]+t*X

@njit
def _update(states,y,sigma,up):
    # Current observation S, dS and d²S and residual y-predicted.
    z=states[0];d=states[1];e=states[2]
    a=z[11]+sigma*sigma;b=z[12];c=z[13]+sigma*sigma
    det=a*c-b*b
    if not det>0.:raise ArithmeticError('Nonpositive innovation covariance')
    i=c/det;j=-b/det;k=a/det
    u=y.real-z[2];v=y.imag-z[3]
    hu=i*u+j*v;hv=j*u+k*v
    a1=d[11];b1=d[12];c1=d[13]
    a2=e[11];b2=e[12];c2=e[13]
    t00=i*a1+j*b1;t01=i*b1+j*c1
    t10=j*a1+k*b1;t11=j*b1+k*c1
    du=-d[2]-a1*hu-b1*hv;dv=-d[3]-b1*hu-c1*hv
    dhu=i*du+j*dv;dhv=j*du+k*dv
    du2=-e[2]-a2*hu-b2*hv-2.*(a1*dhu+b1*dhv)
    dv2=-e[3]-b2*hu-c2*hv-2.*(b1*dhu+c1*dhv)
    ddhu=i*du2+j*dv2;ddhv=j*du2+k*dv2
    dlog=-.5*(t00+t11)+d[2]*hu+d[3]*hv+.5*(a1*hu*hu+2.*b1*hu*hv+c1*hv*hv)
    ddlog=.5*(t00*t00+2.*t01*t10+t11*t11-i*a2-2.*j*b2-k*c2)
    ddlog+=e[2]*hu+e[3]*hv-du*dhu-dv*dhv+.5*(a2*hu*hu+2.*b2*hu*hv+c2*hv*hv)
    up[0,4]=i;up[0,5]=j;up[0,6]=k
    up[1,4]=-t00*i-t01*j;up[1,5]=-t00*j-t01*k;up[1,6]=-t10*j-t11*k
    up[0,7]=hu;up[0,8]=hv;up[1,7]=dhu;up[1,8]=dhv
    # K=C S^-1 and dK=(dC-K dS) S^-1.
    for o in range(2):
        h0=z[7+o];h1=z[9+o];p0=d[7+o];p1=d[9+o]
        k0=h0*i+h1*j;k1=h0*j+h1*k
        g0=p0-k0*a1-k1*b1;g1=p1-k0*b1-k1*c1
        up[0,2*o]=k0;up[0,2*o+1]=k1
        up[1,2*o]=g0*i+g1*j;up[1,2*o+1]=g0*j+g1*k
        z[o]+=h0*hu+h1*hv
        d[o]+=p0*hu+p1*hv+h0*dhu+h1*dhv
        e[o]+=e[7+o]*hu+e[9+o]*hv+2.*(p0*dhu+p1*dhv)+h0*ddhu+h1*ddhv
    # Posterior covariance = Pss-C S^-1 C.T. Its second derivative uses
    # only first gain derivatives and first/second derivatives of C and S.
    for o in range(2):
        k0=up[0,2*o];k1=up[0,2*o+1]
        g0=d[7+o]-k0*a1-k1*b1;g1=d[9+o]-k0*b1-k1*c1
        for t in range(o,2):
            l0=up[0,2*t];l1=up[0,2*t+1]
            ind=4+o+t
            z[ind]-=z[7+o]*l0+z[9+o]*l1
            d[ind]-=g0*l0+g1*l1+k0*d[7+t]+k1*d[9+t]
            e[ind]-=(e[7+o]-k0*a2-k1*b2)*l0+(e[9+o]-k0*b2-k1*c2)*l1
            e[ind]-=k0*e[7+t]+k1*e[9+t]+2.*(g0*up[1,2*t]+g1*up[1,2*t+1])
    for o in range(3):
        states[o,2]=0.;states[o,3]=0.
        for j0 in range(7,14):states[o,j0]=0.
    return dlog,ddlog

@njit
def _boundary(z,d,up):
    # Adjoint and negative Hessian pullback from posterior state at the
    # next period. z and d hold primal and first derivative in packed order.
    f=up[0];g=up[1]
    for k in range(2):
        k0=f[k];k1=f[k+2];p0=g[k];p1=g[k+2]
        z[2+k]=f[7+k]-z[0]*k0-z[1]*k1
        d[2+k]=g[7+k]-d[0]*k0-d[1]*k1-z[0]*p0-z[1]*p1
        j=7+2*k
        z[j]=-z[4]*k0-z[5]*k1;z[j+1]=-z[5]*k0-z[6]*k1
        d[j]=-d[4]*k0-d[5]*k1-z[4]*p0-z[5]*p1
        d[j+1]=-d[5]*k0-d[6]*k1-z[5]*p0-z[6]*p1
    for i in range(2):
        for j in range(i,2):
            k=7+2*j
            z[11+i+j]=f[4+i+j]-f[i]*z[k]-f[i+2]*z[k+1]
            d[11+i+j]=g[4+i+j]-g[i]*z[k]-g[i+2]*z[k+1]-f[i]*d[k]-f[i+2]*d[k+1]

@njit
def _pull(z,c,s,g,r,t,need):
    a=z[0];b=z[1]
    z[0]=c*a-s*b+r*z[2]+t*z[3];z[1]=g*(s*a+c*b)
    if not need:return
    X=z[4];XY=z[5];Y=z[6]
    Xu=z[7];Yu=z[8];Xv=z[9];Yv=z[10]
    U=z[11];UV=z[12];V=z[13]
    hu=c*Xu-s*Yu;hv=c*Xv-s*Yv
    gu=s*Xu+c*Yu;gv=s*Xv+c*Yv
    z[4]=c*c*X-2.*c*s*XY+s*s*Y+2.*(r*hu+t*hv)+r*r*U+2.*r*t*UV+t*t*V
    z[5]=g*(c*s*(X-Y)+(c*c-s*s)*XY+r*gu+t*gv)
    z[6]=g*g*(s*s*X+2.*s*c*XY+c*c*Y)
    z[7]=hu+r*U+t*UV;z[9]=hv+r*UV+t*V
    z[8]=g*gu;z[10]=g*gv

@njit
def _qmean(u,v,a):
    return u[a]+u[a+2]*v[0]+u[a+3]*v[1]+u[a+4]*v[2]+u[a+5]*v[3]

@njit
def _ncol(z,buf,a,out):
    u=buf[a+2];v=buf[a+3];r=buf[a+4];s=buf[a+5]
    out[0]=z[4]*u+z[5]*v+z[7]*r+z[9]*s
    out[1]=z[5]*u+z[6]*v+z[8]*r+z[10]*s
    out[2]=z[7]*u+z[8]*v+z[11]*r+z[12]*s
    out[3]=z[9]*u+z[10]*v+z[12]*r+z[13]*s

@njit
def _dot(buf,a,v):
    return buf[a+2]*v[0]+buf[a+3]*v[1]+buf[a+4]*v[2]+buf[a+5]*v[3]

@njit
def _one(q,p,F,gam,det,nu,sig,clk,vel,y,m,l,h,C,store,updates,terms):
    K=clk.shape[0]
    g=exp(-2.*gam*h);b=sqrt(F*(1.-g*g))
    w=-h*g/b
    ang=2.*pi*(1 if l==0 else m)/S+h*det
    scale=sqrt(h)*nu
    states=np.zeros((3,14))
    z=states[0];d=states[1];e=states[2]
    z[0]=q;z[1]=p
    log1=0.;log2=0.
    for k in range(K):
        for j in range(S):
            a=ang+scale*clk[k,l,j]
            c=cos(a);s=sin(a)
            r=C[0,j];t=C[1,j]
            u=scale*vel[k,l,j]
            buf=store[k,j]
            buf[0]=c;buf[1]=s;buf[2]=u
            _save(z,buf,3,c,s,g,r,t);_save(d,buf,9,c,s,g,r,t)
            _phi(z,c,s,g,r,t,b*b)
            _phi(d,c,s,g,r,t,0.)
            _phi(e,c,s,g,r,t,0.)
            _rotate(e,d,2.*u)
            _rotate2(e,z,u*u)
            _rotate(d,z,u)
        v1,v2=_update(states,y[k,l],sig,updates[k])
        log1+=v1;log2+=v2

    states.fill(0.)
    na=np.empty(4);nc=np.empty(4);nd=np.empty(4)
    deriv=0.;need=l==0 and m>1
    for k in range(K-1,-1,-1):
        _boundary(z,d,updates[k])
        for j in range(S-1,-1,-1):
            buf=store[k,j]
            c=buf[0];s=buf[1];u=buf[2]
            # Pull back the angle sensitivity of the future likelihood first.
            _rotate(d,z,-u)
            a=_qmean(buf,z,3)
            da=_qmean(buf,z,9)+_dot(buf,3,d)
            u0=b*(s*z[0]+c*z[1]);du=b*(s*d[0]+c*d[1])
            weight=w*(.5 if k==0 and j==0 else 1.)
            if l==1:
                deriv+=terms[k,j,0]*da+terms[k,j,1]*a
                deriv+=weight*(terms[k,j,2]*du+terms[k,j,3]*u0)
            elif m==1:
                terms[k,j,0]=weight*u0;terms[k,j,1]=weight*du
                terms[k,j,2]=a;terms[k,j,3]=da
            else:
                _ncol(z,buf,3,na)
                _ncol(z,buf,9,nc)
                _ncol(d,buf,3,nd)
                v=buf[4]-_dot(buf,3,na)
                dv=buf[10]-2.*_dot(buf,9,na)-_dot(buf,3,nd)
                cv=-b*(s*na[0]+c*na[1])
                dc=-b*(s*(nc[0]+nd[0])+c*(nc[1]+nd[1]))
                a2=a*a+v;d2=2.*a*da+dv
                if m==2:
                    terms[k,j,0]=2.*weight*(u0*a+cv)
                    terms[k,j,1]=2.*weight*(du*a+u0*da+dc)
                    terms[k,j,2]=a2;terms[k,j,3]=d2
                else:
                    terms[k,j,0]=3.*weight*(u0*a2+2.*a*cv)
                    terms[k,j,1]=3.*weight*(du*a2+u0*d2+2.*(da*cv+a*dc))
                    terms[k,j,2]=a*(a*a+3.*v)
                    terms[k,j,3]=3.*(a2*da+a*dv)
            _pull(z,c,s,g,C[0,j],C[1,j],need)
            _pull(d,c,s,g,C[0,j],C[1,j],need)
    return log1,log2,deriv

@njit
def _all(q,p,F,gam,det,nu,sig,clk,vel,y,m,tau,C):
    n,K=clk.shape[:2];h=(tau/K)/S
    store=np.empty((K,S,15));updates=np.empty((K,2,9));terms=np.empty((K,S,4))
    out=np.zeros((n,3))
    for i in range(n):
        for l in range(2):
            a,b,c=_one(q[i,l],p[i,l],F[i,l],gam[i,l],det[i,l],nu[i,l],sig[i,l],
                       clk[i],vel[i],y[i],m,l,h,C[l],store,updates,terms)
            out[i,0]+=a;out[i,1]+=b;out[i,2]+=c
    return out

def directional(data,m,y,direction,tau=TAU):
    """Derivatives at t=0 for c+t*direction and fixed complex Y[n,K,2].

    The direction has shape [n,K,2,S] in standard Gaussian coordinates. When
    the two clocks are shared, pass the same underlying direction for both.
    The returned values omit the clock prior, the - sign of any proposed
    shift, and all Gaussian change-of-measure terms.
    """
    if len(data)!=10 or m not in (1,2,3) or not np.isfinite(tau) or tau<=0:
        raise ValueError('Expected period_core.draws, m in {1,2,3} and tau>0')
    clk=np.ascontiguousarray(data[8],dtype=float)
    if clk.ndim!=4 or clk.shape[-2:]!=(2,S) or min(clk.shape[:2])<1:
        raise ValueError('Expected clocks [n,K,2,S]')
    n,K=clk.shape[:2]
    static=[np.asarray(x,dtype=float) for x in data[:7]]
    if any(x.shape!=(n,2) or not np.isfinite(x).all() for x in static):
        raise ValueError('Expected finite static parameters [n,2]')
    if any(np.min(static[i])<=0 for i in (2,3,6)):
        raise ValueError('Positive temperature, damping and sensor std required')
    y=np.asarray(y,dtype=complex,order='C')
    if y.shape!=(n,K,2) or not np.isfinite(y).all():
        raise ValueError('Expected complex observations [n,K,2]')
    vel=np.ascontiguousarray(direction,dtype=float)
    if vel.shape!=clk.shape or not np.isfinite(vel).all() or not np.isfinite(clk).all():
        raise ValueError('Expected finite clocks and directions with the same shape')
    out=_all(*static,clk,vel,y,int(m),float(tau),quadrature(m))
    if not np.isfinite(out).all():raise ArithmeticError('Nonfinite directional derivatives')
    return out
