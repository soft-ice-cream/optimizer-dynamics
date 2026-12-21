"""Linear-cost empty-model conditional fields along a physical nonzero path.

The true thermal innovations xi give u = xi + theta*d(q), where d is the
empty-model thermal score coefficient. With U=(u,eta), eta standardized
sensor noise, Y=o(c)+A(c)U is exactly affine for each fixed clock. The
normal posterior under the *empty* model has mean mu and projector Pi.
For a direction v in standard clock units and fixed Y, the kernel returns
the pointwise horizontal transport Udot=mu'+Pi' (U-mu). The input U need
only satisfy the affine observation constraint. No claim is made that
samples at nonzero coupling already follow the empty posterior.

Only NumPy, Numba and the frozen local filter primitives are used.
"""
from common import np
from dataclasses import dataclass,field
from math import sin,cos,sqrt,pi,exp
from numba import njit
from period_core import S,TAU,quadrature
from period_global_shift import _phi,_save,_rotate,_boundary,_pull,_ncol,_qmean,_dot

@dataclass
class Fields:
    y: np.ndarray
    ell: np.ndarray
    q: np.ndarray
    u: np.ndarray
    qhat: np.ndarray
    uhat: np.ndarray
    varq: np.ndarray
    covqu: np.ndarray
    qdot: np.ndarray
    udot: np.ndarray
    eta: np.ndarray
    etahat: np.ndarray
    etadot: np.ndarray
    _cache: tuple=field(repr=False)

@njit
def _path(q0,p0,g,b,det,nu,sig,xi,clock,err,m,h,theta,C,y,q,u,co,si):
    K=xi.shape[0]
    x=q0.copy();p=p0.copy()
    omega=np.array([2*pi/S+h*det[0],2*pi*m/S+h*det[1]])
    for k in range(K):
        for l in range(2):
            y[k,l]=complex(sig[l]*err[k,l,0],sig[l]*err[k,l,1])
        for j in range(S):
            half=.5 if k==0 and j==0 else 1.
            f1=m*x[0]**(m-1)*x[1];f2=x[0]**m
            for l in range(2):
                f=f1 if l==0 else f2
                a=omega[l]+sqrt(h)*nu[l]*clock[k,l,j]
                c=cos(a);s=sin(a)
                co[k,l,j]=c;si[k,l,j]=s
                q[k,l,j]=x[l]
                if j%2==0:
                    y[k,l]+=complex(C[l,0,j]*x[l],C[l,1,j]*x[l])
                r=theta*h*half*f
                e=xi[k,l,j]
                u[k,l,j]=e-g[l]*r/b[l]
                v=g[l]*(p[l]-r)+b[l]*e
                x[l],p[l]=c*x[l]+s*v,c*v-s*x[l]
                if not abs(x[l])<1.e6:raise ArithmeticError('Unbounded physical path')

@njit
def _observe(z,d,y,sigma,up):
    # Primal and first tangent, fixing Y. up[0] stores K, S^-1, S^-1 innovation.
    a=z[11]+sigma*sigma;b=z[12];c=z[13]+sigma*sigma
    det=a*c-b*b
    if not det>0.:raise ArithmeticError('Nonpositive innovation covariance')
    i=c/det;j=-b/det;k=a/det
    u=y.real-z[2];v=y.imag-z[3]
    hu=i*u+j*v;hv=j*u+k*v
    a1=d[11];b1=d[12];c1=d[13]
    t00=i*a1+j*b1;t01=i*b1+j*c1
    t10=j*a1+k*b1;t11=j*b1+k*c1
    du=-d[2]-a1*hu-b1*hv;dv=-d[3]-b1*hu-c1*hv
    dhu=i*du+j*dv;dhv=j*du+k*dv
    dlog=-.5*(t00+t11)+d[2]*hu+d[3]*hv+.5*(a1*hu*hu+2.*b1*hu*hv+c1*hv*hv)
    up[0,4]=i;up[0,5]=j;up[0,6]=k
    up[1,4]=-t00*i-t01*j;up[1,5]=-t00*j-t01*k;up[1,6]=-t10*j-t11*k
    up[0,7]=hu;up[0,8]=hv;up[1,7]=dhu;up[1,8]=dhv
    for o in range(2):
        h0=z[7+o];h1=z[9+o];p0=d[7+o];p1=d[9+o]
        k0=h0*i+h1*j;k1=h0*j+h1*k
        g0=p0-k0*a1-k1*b1;g1=p1-k0*b1-k1*c1
        up[0,2*o]=k0;up[0,2*o+1]=k1
        up[1,2*o]=g0*i+g1*j;up[1,2*o+1]=g0*j+g1*k
        z[o]+=h0*hu+h1*hv
        d[o]+=p0*hu+p1*hv+h0*dhu+h1*dhv
    for o in range(2):
        for t in range(o,2):
            k0=up[0,2*t];k1=up[0,2*t+1]
            ind=4+o+t
            z[ind]-=z[7+o]*k0+z[9+o]*k1
            d[ind]-=d[7+o]*k0+d[9+o]*k1+z[7+o]*up[1,2*t]+z[9+o]*up[1,2*t+1]
    z[2]=0.;z[3]=0.;d[2]=0.;d[3]=0.
    for j0 in range(7,14):z[j0]=0.;d[j0]=0.
    return dlog

@njit
def _smooth(q,p,g,b,sig,scale,l,C,co,si,v,y,qh,uh,varq,cov,du,eh,de,store,updates,cache):
    K=y.shape[0]
    z=np.zeros(14);d=np.zeros(14)
    z[0]=q;z[1]=p
    ell=0.
    for k in range(K):
        for j in range(S):
            c=co[k,l,j];s=si[k,l,j];w=scale*v[k,l,j]
            r=C[0,j];t=C[1,j]
            x=store[k,j];x[0]=c;x[1]=s;x[2]=w
            _save(z,x,3,c,s,g,r,t)
            _phi(z,c,s,g,r,t,b*b)
            _phi(d,c,s,g,r,t,0.)
            _rotate(d,z,w)
        ell+=_observe(z,d,y[k,l],sig,updates[k])
        for t in range(7):cache[k,l,t]=updates[k,0,t]
    z.fill(0.);d.fill(0.)
    na=np.empty(4)
    for k in range(K-1,-1,-1):
        _boundary(z,d,updates[k])
        eh[k,l,0]=sig*z[2];eh[k,l,1]=sig*z[3]
        de[k,l,0]=sig*d[2];de[k,l,1]=sig*d[3]
        for j in range(S-1,-1,-1):
            x=store[k,j]
            c=x[0];s=x[1]
            _rotate(d,z,-x[2])
            qh[k,l,j]=_qmean(x,z,3)
            uh[k,l,j]=b*(s*z[0]+c*z[1])
            du[k,l,j]=b*(s*d[0]+c*d[1])
            _ncol(z,x,3,na)
            r=x[4]-_dot(x,3,na)
            if r < -1.e-9:raise ArithmeticError('Negative smoothed variance')
            varq[k,l,j]=max(0.,r)
            cov[k,l,j]=-b*(s*na[0]+c*na[1])
            _pull(z,c,s,g,C[0,j],C[1,j],True)
            _pull(d,c,s,g,C[0,j],C[1,j],True)
    return ell

@njit
def _transport(q0,p0,g,b,sig,scale,l,C,co,si,v,u,uh,dq,du,de,updates):
    # Pi' z = -A.T (A A.T)^-1 A' z when A z = 0. Generate A'(U-mu)
    # while filtering its negative with zero initial state and the same gains.
    K=u.shape[0]
    x=p=px=pp=a0=a1=0.
    for k in range(K):
        r=t=0.
        for j in range(S):
            c=co[k,l,j];s=si[k,l,j];w=scale*v[k,l,j]
            r-=C[0,j]*(px+a0);t-=C[1,j]*(px+a0)
            e=g*p+b*(u[k,l,j]-uh[k,l,j])
            x,p=c*x+s*e,c*e-s*x
            px,pp=c*px+s*g*pp+w*p,c*g*pp-s*px-w*x
            a0,a1=c*a0+s*g*a1,c*g*a1-s*a0
        z=updates[k,0]
        z[7]=z[4]*r+z[5]*t;z[8]=z[5]*r+z[6]*t
        a0+=z[0]*r+z[1]*t;a1+=z[2]*r+z[3]*t
    a0=a1=0.
    for k in range(K-1,-1,-1):
        z=updates[k,0]
        r=z[7]-z[0]*a0-z[2]*a1;t=z[8]-z[1]*a0-z[3]*a1
        de[k,l,0]+=sig*r;de[k,l,1]+=sig*t
        for j in range(S-1,-1,-1):
            c=co[k,l,j];s=si[k,l,j]
            vel=s*a0+c*a1
            du[k,l,j]+=b*vel
            a0,a1=c*a0-s*a1+C[0,j]*r+C[1,j]*t,g*vel
    # Replay the affine empty model with the transported noise tangent.
    x=q0;p=p0;px=pp=0.
    for k in range(K):
        for j in range(S):
            c=co[k,l,j];s=si[k,l,j];w=scale*v[k,l,j]
            dq[k,l,j]=px
            e=g*p+b*u[k,l,j]
            x,p=c*x+s*e,c*e-s*x
            f=g*pp+b*du[k,l,j]
            px,pp=c*px+s*f+w*p,c*f-s*px-w*x

@njit
def _all(q0,p0,g,b,det,nu,sig,xi,clock,err,m,h,theta,v,C):
    n,K=clock.shape[:2]
    y=np.empty((n,K,2),np.complex128);ell=np.zeros(n)
    q=np.empty_like(xi);u=np.empty_like(xi);qh=np.empty_like(xi);uh=np.empty_like(xi)
    varq=np.empty_like(xi);cov=np.empty_like(xi);dq=np.empty_like(xi);du=np.empty_like(xi)
    eh=np.empty_like(err);de=np.empty_like(err)
    co=np.empty_like(xi);si=np.empty_like(xi);cache=np.empty((n,K,2,7))
    store=np.empty((K,S,9));updates=np.empty((K,2,9))
    for i in range(n):
        _path(q0[i],p0[i],g[i],b[i],det[i],nu[i],sig[i],xi[i],clock[i],err[i],
              m,h,theta[i],C,y[i],q[i],u[i],co[i],si[i])
        for l in range(2):
            scale=sqrt(h)*nu[i,l]
            ell[i]+=_smooth(q0[i,l],p0[i,l],g[i,l],b[i,l],sig[i,l],scale,l,C[l],co[i],si[i],
                 v[i],y[i],qh[i],uh[i],varq[i],cov[i],du[i],eh[i],de[i],store,updates,cache[i])
            _transport(q0[i,l],p0[i,l],g[i,l],b[i,l],sig[i,l],scale,l,C[l],co[i],si[i],
                       v[i],u[i],uh[i],dq[i],du[i],de[i],updates)
    return y,ell,q,u,qh,uh,varq,cov,dq,du,eh,de,co,si,cache

def fields(data,m,theta,direction,tau=TAU):
    """Return matched physical fields and fixed-Y transport for c+t*direction.

    theta is scalar or shape [n]. The standard-clock direction has the
    same shape as data[8], with common components for a shared clock. Pass
    None for zero. eta, etahat, etadot use normalized sensor coordinates.
    q and qdot refer to pre-kick displacements. ell omits the clock prior.
    """
    if len(data)!=10 or m not in (1,2,3) or not np.isfinite(tau) or tau<=0:
        raise ValueError('Expected period_core.draws, m in {1,2,3}, tau>0')
    d=tuple(np.ascontiguousarray(x,dtype=float) for x in data)
    if d[7].ndim!=4:raise ValueError('Expected thermal draws [n,K,2,S]')
    n,K=d[7].shape[:2]
    shapes=[(n,2)]*7+[(n,K,2,S)]*2+[(n,K,2,2)]
    if min(n,K)<1 or any(x.shape!=s or not np.isfinite(x).all() for x,s in zip(d,shapes)):
        raise ValueError('Invalid draw shapes or values')
    if any(np.min(d[i])<=0 for i in (2,3,6)):
        raise ValueError('Positive temperature, damping and sensor std required')
    theta=np.array(np.broadcast_to(theta,(n,)),dtype=float,copy=True)
    v=np.zeros_like(d[8]) if direction is None else np.array(direction,dtype=float,order='C',copy=True)
    if v.shape!=d[8].shape or not np.isfinite(v).all() or not np.isfinite(theta).all():
        raise ValueError('Expected finite theta, direction of clock shape')
    h=(float(tau)/K)/S
    # Match scalar libm exp in the physical simulator for small h.
    g=np.fromiter((exp(-2.*x*h) for x in d[3].flat),dtype=float,count=n*2).reshape(n,2)
    b=np.sqrt(d[2]*(1.-g*g))
    if not np.all(b>0.):raise ValueError('Vanishing thermal standard deviation')
    C=quadrature(m)
    out=_all(d[0],d[1],g,b,*d[4:],int(m),h,theta,v,C)
    if any(not np.isfinite(x).all() for x in out):raise ArithmeticError('Nonfinite posterior field')
    return Fields(*out[:10],d[9],*out[10:12],(g,b,C,*out[12:]))

@njit
def _cov(g,b,C,co,si,cache,aq,au,bq,bu,diag):
    # In latent standard-normal coordinates a becomes w=Q.T a_q+a_u.
    # Apply Pi=I-A.T (A A.T)^-1 A through the innovation whitening map.
    n,K=co.shape[:2]
    ans=np.zeros(n)
    wa=np.empty((K,S));wb=np.empty((K,S))
    for i in range(n):
        total=0.
        for l in range(2):
            g0=g[i,l];b0=b[i,l]
            r0=r1=t0=t1=0.
            for k in range(K-1,-1,-1):
                for j in range(S-1,-1,-1):
                    c=co[i,k,l,j];s=si[i,k,l,j]
                    h=s*r0+c*r1
                    x=au[i,k,l,j]+b0*h
                    r0,r1=c*r0-s*r1+aq[i,k,l,j],g0*h
                    if diag:y=x
                    else:
                        h=s*t0+c*t1
                        y=bu[i,k,l,j]+b0*h
                        t0,t1=c*t0-s*t1+bq[i,k,l,j],g0*h
                    wa[k,j]=x;wb[k,j]=y
                    total+=x*y
            r0=r1=t0=t1=0.
            for k in range(K):
                u=v=x=y=0.
                for j in range(S):
                    c=co[i,k,l,j];s=si[i,k,l,j]
                    a=C[l,0,j];d=C[l,1,j]
                    u+=a*r0;v+=d*r0
                    h=g0*r1+b0*wa[k,j]
                    r0,r1=c*r0+s*h,c*h-s*r0
                    if not diag:
                        x+=a*t0;y+=d*t0
                        h=g0*t1+b0*wb[k,j]
                        t0,t1=c*t0+s*h,c*h-s*t0
                if diag:x=u;y=v
                z=cache[i,k,l]
                total-=x*(z[4]*u+z[5]*v)+y*(z[5]*u+z[6]*v)
                r0-=z[0]*u+z[1]*v;r1-=z[2]*u+z[3]*v
                if not diag:
                    t0-=z[0]*x+z[1]*y;t1-=z[2]*x+z[3]*y
        ans[i]=total
    return ans

def covariance(f,a,b=None):
    """Conditional covariance of two sums over pre-kick q and thermal u.

    Supply each set of coefficients as (a_q,a_u) or [n,K,2,S,2]. Omitting
    b gives the variance. Weights are frozen for each record, even when
    calculated on the physical simulation. Only the empty posterior is used.
    """
    def parse(value):
        if isinstance(value,tuple) and len(value)==2:x,y=value
        else:
            z=np.asarray(value,dtype=float)
            if z.shape!=f.u.shape+(2,):raise ValueError('Expected tuple or [n,K,2,S,2]')
            x=z[...,0];y=z[...,1]
        values=(np.ascontiguousarray(x,dtype=float),np.ascontiguousarray(y,dtype=float))
        if any(q.shape!=f.u.shape or not np.isfinite(q).all() for q in values):
            raise ValueError('Expected finite weights with q,u shapes')
        return values
    a=parse(a);diag=b is None
    b=a if diag else parse(b)
    out=_cov(*f._cache,*a,*b,diag)
    if not np.isfinite(out).all():raise ArithmeticError('Nonfinite projected covariance')
    return out
