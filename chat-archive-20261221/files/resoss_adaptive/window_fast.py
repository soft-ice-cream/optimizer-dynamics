"""Fixed 5-sideband, two-clock physical likelihood, single-threaded float64.

The observation and statistical target are identical to sideband.grid(...,p=5,physical=True).
The solver performs one local symmetric elimination instead of storing or inverting batched matrices.
"""
from common import np
import sideband as sb
import numba as nb
from math import log

# Keep operation ordering except fused multiply-add. No parallel compilation or on-disk cache.
_RULE=dict(nogil=True,cache=False,fastmath={'contract'})
def _tables():
    D,W,H,E=sb.precompute(5)
    # Order in each augmented block: previous carrier increment, sidebands, next carrier, 3 RHS.
    idx=np.r_[4:13,0:4]
    coeff=np.zeros((12,16,16))
    # Entries 11 and 10  (additive physical heat and observation variance) are constant per record.
    coeff[11,:13,:13]=H[np.ix_(idx,idx)]
    coeff[10,:13,:13]=E[np.ix_(idx,idx)]
    ids=((0,0),(0,1),(1,1),(2,2),(2,3),(3,3),(0,2),(0,3),(1,2),(1,3))
    for h,(i,j) in enumerate(ids):
        q=np.zeros((4,4));q[i,j]=q[j,i]=1.
        coeff[h,:13,:13]=(W@q.flatten()).reshape(13,13)[np.ix_(idx,idx)]
    # The exact trapezoidal micro-force is quadratic in the four rotating coordinates.
    A=np.eye(4)
    def project(x):
        x=x[:,::2]+1j*x[:,1::2]
        v=sb.force(x[:,None])[:,0]
        return (np.einsum('rij,nrj->ni',D,v)/16)[:,idx]
    diag=project(A)
    quadratic=np.zeros((10,13))
    for h,(i,j) in enumerate(ids):
        quadratic[h]=diag[i] if i==j else project(A[[i]]+A[[j]])[0]-diag[i]-diag[j]
    return np.ascontiguousarray(coeff.reshape(12,256)),np.ascontiguousarray(D.mean(0)[idx]),quadratic

_COEF,_MEAN,_FORCE=_tables()
_GAM=sb.GAM
_THERMAL=sb.R
_BASIS=sb.basis(5)

@nb.njit(**_RULE)
def _reduce(A,B,P,Q,start):
    # The two clock branches share sparsity but not pivots. The lower-right 3x3
    # is minus the Gram matrix. Fixed width updates admit SIMD; lower entries are unused.
    d=1.;e=1.
    for i in range(start,9):
        v=A[i,i];u=B[i,i]
        if not (v>0. and u>0.):return np.nan,np.nan
        d*=v;e*=u;inv=1./v;inv1=1./u
        for j in range(i+1,8):
            f=A[i,j]*inv;g=B[i,j]*inv1
            for k in range(16):
                A[j,k]-=f*A[i,k]
                B[j,k]-=g*B[i,k]
        for j in range(max(8,i+1),13):
            f=A[i,j]*inv;g=B[i,j]*inv1
            for k in range(8,16):
                A[j,k]-=f*A[i,k]
                B[j,k]-=g*B[i,k]
        x=A[i,13];y=A[i,14];z=A[i,15]
        A[13,13]-=x*inv*x;A[13,14]-=x*inv*y;A[13,15]-=x*inv*z
        A[14,14]-=y*inv*y;A[14,15]-=y*inv*z;A[15,15]-=z*inv*z
        x=B[i,13];y=B[i,14];z=B[i,15]
        B[13,13]-=x*inv1*x;B[13,14]-=x*inv1*y;B[13,15]-=x*inv1*z
        B[14,14]-=y*inv1*y;B[14,15]-=y*inv1*z;B[15,15]-=z*inv1*z
    for j in range(4):
        for k in range(j,7):
            P[j,k]=A[9+j,9+k];Q[j,k]=B[9+j,9+k]
            if k<4:
                P[k,j]=A[9+j,9+k];Q[k,j]=B[9+j,9+k]
    return np.log(d),np.log(e)

@nb.njit(**_RULE)
def _merge(A,P,aa,ab,ba,bb):
    # Incorporate a previous carrier result after changing basis to the current Cartesian frame.
    for i in range(4):
        a=aa if i<2 else ba
        b=ab if i<2 else bb
        if i%2==0:b=-b
        j=i^1
        for k in range(i,4):
            c=aa if k<2 else ba
            d=ab if k<2 else bb
            if k%2==0:d=-d
            l=k^1
            A[i,k]+=c*(a*P[i,k]+b*P[j,k])+d*(a*P[i,l]+b*P[j,l])
        for k in range(4,7):
            A[i,9+k]+=a*P[i,k]+b*P[j,k]

@nb.njit(**_RULE)
def _finish(A,ld,eps,out):
    # Eliminate the static, zero-mean Gaussian frequency mismatch.
    k=(1.3*eps)**2/3.
    a=1.-k*A[15,15]
    x=A[13,15];y=A[14,15]
    t=k/a
    out[0]=-.5*(ld+log(a)-A[13,13]-t*x*x)
    out[1]=eps*(-A[13,14]-t*x*y)
    out[2]=eps*eps*(-A[14,14]-t*y*y)

@nb.njit(**_RULE)
def _batch(z,u,rad,change,alt,side,speed,noise,eps):
    n=len(z)
    result=np.empty((n,2,3))
    L=np.zeros((16,16));H=np.zeros((16,16))
    PL=np.empty((4,7));PH=np.empty((4,7))
    template=np.zeros(256)
    lf=L.reshape(256);hf=H.reshape(256)
    heat=eps*_THERMAL
    for i in range(n):
        for j in range(13,16):
            for k in range(j,16):
                L[j,k]=0.;H[j,k]=0.
        for h in range(208):
            template[h]=heat*_COEF[11,h]+noise[i]*_COEF[10,h]
        weight=eps*speed[i]
        ld0=0.;ld1=0.
        for r in range(12):
            a=u[i,r,0];b=u[i,r,1];c=u[i,r,2];d=u[i,r,3]
            a2=a*a+b*b;c2=c*c+d*d
            rx=rad[i,r,0];ry=rad[i,r,1]
            # O^T S O - eps*thermal*I, factoring out the two signed clock directions.
            h0=heat*(a2-1.);h1=heat*(c2-1.)
            x=-b*rx;y=a*rx;w=-2.*d*ry;v=2.*c*ry
            m0=weight*x*x+h0;m1=weight*x*y;m2=weight*y*y+h0
            m3=weight*w*w+h1;m4=weight*w*v;m5=weight*v*v+h1
            m6=weight*x*w;m7=weight*x*v;m8=weight*y*w;m9=weight*y*v
            for k in range(208):
                base=(template[k]+m0*_COEF[0,k]+m1*_COEF[1,k]+m2*_COEF[2,k]+
                      m3*_COEF[3,k]+m4*_COEF[4,k]+m5*_COEF[5,k])
                lf[k]=base
                hf[k]=base+m6*_COEF[6,k]+m7*_COEF[7,k]+m8*_COEF[8,k]+m9*_COEF[9,k]
            # Unrotated drift and mismatch. The sign in front of the drift is negative.
            x=eps*(_GAM*rx-.5*_THERMAL/rx)
            y=eps*(_GAM*ry-.5*_THERMAL/ry)
            da=a*x;db=b*x;dc=c*y;dd=d*y
            e=z[i,r,0];f=z[i,r,1];g=z[i,r,2];h=z[i,r,3]
            f0=e*e;f1=e*f;f2=f*f;f3=g*g;f4=g*h;f5=h*h
            f6=e*g;f7=e*h;f8=f*g;f9=f*h
            for j in range(13):
                y0=da*_MEAN[j,0]+db*_MEAN[j,1]+dc*_MEAN[j,2]+dd*_MEAN[j,3]
                if j>=4 and j<9:y0+=side[i,r,j-4]
                y1=(f0*_FORCE[0,j]+f1*_FORCE[1,j]+f2*_FORCE[2,j]+
                    f3*_FORCE[3,j]+f4*_FORCE[4,j]+f5*_FORCE[5,j]+
                    f6*_FORCE[6,j]+f7*_FORCE[7,j]+f8*_FORCE[8,j]+f9*_FORCE[9,j])
                y2=.5*(w*_MEAN[j,2]+v*_MEAN[j,3])
                L[j,13]=y0;H[j,13]=y0
                L[j,14]=y1;H[j,14]=y1
                L[j,15]=y2;H[j,15]=y2
            start=4
            if r!=0:
                start=0
                # Apply O_r^{-1} to the entire current increment. Keep its log Jacobian.
                fa=1./a2;fc=1./c2
                p=u[i,r-1,0];q=u[i,r-1,1];s=u[i,r-1,2];t=u[i,r-1,3]
                aa=(a*p+b*q)*fa;ab=(b*p-a*q)*fa
                ba=(c*s+d*t)*fc;bb=(d*s-c*t)*fc
                _merge(L,PL,aa,ab,ba,bb)
                _merge(H,PH,aa,ab,ba,bb)
                y0=change[i,r-1,0];y1=change[i,r-1,1]
                y2=change[i,r-1,2];y3=change[i,r-1,3];y4=alt[i,r-1]
                r0=(a*y0-b*y1)*fa;r1=(b*y0+a*y1)*fa
                L[0,13]+=r0;H[0,13]+=r0
                L[1,13]+=r1;H[1,13]+=r1
                L[2,13]+=(c*y2-d*y3)*fc
                L[3,13]+=(d*y2+c*y3)*fc
                H[2,13]+=(c*y2-d*y4)*fc
                H[3,13]+=(d*y2+c*y4)*fc
                jac=2.*log(a2*c2)
                ld0+=jac;ld1+=jac
            p0,p1=_reduce(L,H,PL,PH,start)
            ld0+=p0;ld1+=p1
        _finish(L,ld0,eps,result[i,0])
        _finish(H,ld1,eps,result[i,1])
    return result

def _fetch(y,eps):
    f=sb.fetch(y,eps)
    alt=.5*(f['r'][:,1:,1]+f['r'][:,:-1,1])*(2*f['t'][:,:,0]+np.angle(f['h'][:,1:]*f['h'][:,:-1].conj()))
    return (np.ascontiguousarray(f['z']).view(float),np.ascontiguousarray(f['u']).view(float),
            f['r'],f['d'],alt,y@_BASIS,f['speed'],f['v'])

_FILTER=sb.FIL
_POWER=float(sb.POWER)
_SIDE=sb.SIDE
@nb.njit(nogil=True,cache=False)
def _signals(y,z,eps):
    n=len(z)
    u=np.empty_like(z)
    r=np.empty((n,12,2))
    d=np.empty((n,11,4))
    alt=np.empty((n,11))
    speed=np.empty(n)
    noise=np.empty(n)
    fallback=np.zeros(n,np.bool_)
    for i in range(n):
        high=0.
        for j in range(188):
            val=(y[i,j]*_FILTER[0]+y[i,j+1]*_FILTER[1]+y[i,j+2]*_FILTER[2]+
                 y[i,j+3]*_FILTER[3]+y[i,j+4]*_FILTER[4])
            high+=val*val
        high/=188.*16.*_POWER
        s=0.;t=0.;k=0.;l=0.
        prev_x=0.;prev_y=0.;prev_h=0.;prev_w=0.
        for j in range(12):
            a=z[i,j,0];b=z[i,j,1];c=z[i,j,2];e=z[i,j,3]
            x=np.sqrt(a*a+b*b)
            v=np.sqrt(c*c+e*e)
            if not (x>1.e-12 and v>1.e-12):
                # The reference's polar transform can be singular here.
                fallback[i]=True
                x=max(x,1.e-12);v=max(v,1.e-12)
                if x==1.e-12:a=1.e-12;b=0.
                if v==1.e-12:c=1.e-12;e=0.
            ar=a/x;ai=b/x;br=c/v;bi=e/v
            u[i,j,0]=ar;u[i,j,1]=ai;u[i,j,2]=br;u[i,j,3]=bi
            hr=br*(ar*ar-ai*ai)+bi*(2.*ar*ai)
            hi=bi*(ar*ar-ai*ai)-br*(2.*ar*ai)
            x=max(.04,x);v=max(.04,v)
            rx=max(.2,x);rv=max(.2,v)
            r[i,j,0]=rx;r[i,j,1]=rv
            s+=rx*rx;t+=rv*rv
            if j:
                a0=z[i,j-1,0];b0=z[i,j-1,1];c0=z[i,j-1,2];e0=z[i,j-1,3]
                x1=b*a0-a*b0;y1=a*a0+b*b0
                x2=e*c0-c*e0;y2=c*c0+e*e0
                x3=hi*prev_h-hr*prev_w;y3=hr*prev_h+hi*prev_w
                if (abs(x1)<-1.e-12*y1 or abs(x2)<-1.e-12*y2 or abs(x3)<-1.e-12*y3):
                    fallback[i]=True
                p=np.arctan2(x1,y1)
                q=np.arctan2(x2,y2)
                psi=np.arctan2(x3,y3)
                k+=p*p;l+=q*q
                d[i,j-1,0]=x-prev_x
                d[i,j-1,2]=v-prev_y
                d[i,j-1,1]=.5*(rx+r[i,j-1,0])*p
                rv=.5*(rv+r[i,j-1,1])
                d[i,j-1,3]=rv*q
                alt[i,j-1]=rv*(2.*p+psi)
            prev_x=x;prev_y=v;prev_h=hr;prev_w=hi
        s/=12.;t/=12.;k/=11.;l/=11.
        var=high;rate=0.
        for _ in range(2):
            h=_THERMAL*eps+2.*var
            f=(k-h/s)/eps
            g=(l-h/t)/eps
            rate=min(1.75**2,max(.25,.3*1.125**2+.7*.75*(f+.25*g)))
            off=eps/(256.*_POWER)*((2.*_THERMAL+s*rate)*_SIDE[0]+(2.*_THERMAL+4.*t*rate)*_SIDE[1])
            var=min(.16**2,max(.018**2,high-off))
        speed[i]=rate;noise[i]=var
    return u,r,d,alt,speed,noise,fallback

def _fast_fetch(y,eps):
    flat=y.reshape(-1,16)
    z=np.ascontiguousarray(y@sb.sa.BASIS).view(np.float64)
    u,r,d,alt,speed,noise,bad=_signals(y.reshape(-1,192),z,float(eps))
    return (z,u,r,d,alt,(flat@_BASIS).reshape(-1,12,5),speed,noise),bad

def reference(y,eps):
    return sb.grid(y,sb.fetch(y,eps),eps,p=5,physical=True)

def cell(y,eps):
    """Return [[null log weight, linear coefficient, quadratic coefficient], ...] for both clocks."""
    y=np.ascontiguousarray(y,dtype=np.float64).reshape(-1,12,16)
    if not (eps>0 and np.isfinite(eps) and np.isfinite(y).all()):
        raise ValueError('Expected finite real inputs and positive finite eps')
    data,bad=_fast_fetch(y,eps)
    out=_batch(*data,float(eps))
    bad|=~np.isfinite(out).all(axis=(1,2))
    if bad.any():out[bad]=reference(y[bad],eps)
    return out

def as_score(columns,lam):
    q=columns.copy()
    q[:,1,0]=np.clip(q[:,1,0]-q[:,0,0],-14.,14.)
    q[:,0,0]=0.
    return sb.score(q,lam)

def predict(y,eps,lam):
    return as_score(cell(y,eps),lam)

_K=np.array(sb.K)
_WEIGHTS=.25*np.array(sb.V)

@nb.njit(**_RULE)
def _signed_score(grid,lam):
    # The same four-node quadrature as sb.score, expanded over both signs.
    # A single max shift is common to the two clock types and all integration nodes.
    out=np.empty(len(grid))
    a=np.empty((2,4));b=np.empty((2,4))
    for i in range(len(grid)):
        h=max(-14.,min(14.,grid[i,1,0]-grid[i,0,0]))
        peak=-np.inf
        for clock in range(2):
            w=0. if clock==0 else h
            x=grid[i,clock,1];y=grid[i,clock,2]
            for j in range(4):
                k=lam*_K[j]
                r=w-.5*y*k*k
                a[clock,j]=r+x*k
                b[clock,j]=r-x*k
                peak=max(peak,a[clock,j],b[clock,j])
        total=0.
        for clock in range(2):
            for j in range(4):
                total+=_WEIGHTS[j]*(np.exp(a[clock,j]-peak)+np.exp(b[clock,j]-peak))
        out[i]=(peak+log(total))-np.log1p(np.exp(h))
    return out

def predict_compiled(y,eps,lam):
    """Same quadrature, scored with a single Numba kernel rather than SciPy logsumexp."""
    return _signed_score(cell(y,eps),float(lam))
