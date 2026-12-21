"""Physical simulator and conditionally unbiased 1:m resonance training labels.
The two sensors are independent. Outputs are per-period demodulated displacements.
All thermal scores are differentiated with respect to the physical slow coupling.
"""
from common import *
try:
    from numba import njit
except ModuleNotFoundError:
    # Training from precomputed features does not need Numba.
    def njit(fn):
        def required(*args,**kw):
            raise ModuleNotFoundError('Use the NumPy + Numba environment for the microstep simulator.')
        return required
from math import sin,cos,pi,sqrt,exp
S=32
P=S//2
TAU=.72
NAMES=['path','resonant','endpoint','bridge','exact1','hybrid','sensor','frozen']
def draws(n,K,m,seed,tau=TAU,clock='mix'):
    if m not in (1,2,3) or K<1 or n<1 or tau<=0:raise ValueError('Invalid frequency or time range.')
    g=np.random.default_rng(seed)
    amp=np.sqrt(2*g.uniform(.45,1.85,(n,2)))
    phi=g.uniform(-np.pi,np.pi,(n,2))
    q=amp*np.cos(phi);v=-amp*np.sin(phi)
    th=g.uniform(.18,.75,(n,2))
    gam=g.uniform(.055,.22,(n,2))
    det=np.zeros_like(gam);det[:,1]=g.uniform(-1.3,1.3,n)
    speed=g.uniform(.5,1.75,(n,1))*np.array([[1.,m]])
    sig=g.uniform(.018,.16,(n,2))
    com=g.random(n)<.5
    if clock!='mix':
        if clock not in ('shared','independent'):raise ValueError('Unknown clock type.')
        com[:]=clock=='shared'
    e=g.standard_normal((n,K,2,S))
    c=g.standard_normal((n,K,2,S))
    c[com,:,1,:]=c[com,:,0,:]
    err=g.standard_normal((n,K,2,2))
    return q,v,th,gam,det,speed,sig,e,c,err
def quadrature(m):
    omega=np.arange(S)*2*np.pi/S
    z=np.stack([np.exp(1j*omega),np.exp(1j*omega*m)])
    B=np.stack([z.real,-z.imag],axis=1)*np.sqrt(2.)/P
    B[:,:,1::2]=0.
    return B
@njit
def project(g,b,c,s,coef,sig,eta,err,xh,qm,var,dq,d0,tmp,arrays):
    """Whiten endpoint and carrier observation innovations, in that order."""
    A,z,H=arrays
    L=tmp
    for k in range(4):
        q=1. if k==0 else 0.
        p=1. if k==1 else 0.
        w=sig*err[k-2] if k>1 else 0.
        for j in range(S-1,-1,-1):
            h=s[j]*q+c[j]*p
            q=c[j]*q-s[j]*p+(coef[k-2,j] if k>1 else 0.)
            p=g*h
            A[k,j]=b*h
            w+=A[k,j]*eta[j]
        z[k]=w
    for k in range(4):
        for l in range(k+1):
            w=sig**2 if k==l and k>1 else 0.
            for j in range(S):w+=A[k,j]*A[l,j]
            for t in range(l):w-=L[k,t]*L[l,t]
            if k==l:
                if not w>0.:raise ArithmeticError('Singular endpoint projection')
                L[k,l]=sqrt(w)
            else:L[k,l]=w/L[l,l]
    d1=v1=d2=v2=0.
    for k in range(4):
        for l in range(k):
            z[k]-=L[k,l]*z[l]
            for j in range(S):A[k,j]-=L[k,l]*A[l,j]
        z[k]/=L[k,k]
        w=0.
        for j in range(S):
            A[k,j]/=L[k,k]
            w+=A[k,j]*d0[j]
        d2+=w*z[k];v2+=w*w
        if k==1:d1=d2;v1=v2
    # Unconditioned thermal variance and covariance with the four white innovations.
    H.fill(0.)
    xx=xy=yy=0.
    for j in range(S):
        xh[j]=0.;var[j]=xx;dq[j]=0.
        for k in range(4):
            a=H[0,k];p=H[1,k]
            xh[j]+=z[k]*A[k,j]
            qm[j]+=a*z[k]
            var[j]-=a*a
            dq[j]-=a*A[k,j]
            p=g*p+b*A[k,j]
            H[0,k]=c[j]*a+s[j]*p
            H[1,k]=c[j]*p-s[j]*a
        xy*=g
        yy=yy*g*g+b*b
        t=c[j]*s[j];u=c[j]*c[j];v=s[j]*s[j]
        xx,xy,yy=(u*xx+2*t*xy+v*yy,t*(yy-xx)+(u-v)*xy,u*yy-2*t*xy+v*xx)
    return d1,v1,d2,v2
@njit
def moment(a,v,k):
    if k==0:return 1.
    if k==1:return a
    if k==2:return a*a+v
    if k==3:return a*(a*a+3*v)
    if k<0:return 0.
    raise ValueError('Order out of range.')
@njit
def exact_first(m,xh,qm,var,dq,weight):
    e=0.
    for j in range(S):
        a=qm[0,j];r=var[0,j]
        u=xh[0,j]*moment(a,r,m-1)
        u+=(m-1)*dq[0,j]*moment(a,r,m-2)
        e+=weight[0,j]*m*u*qm[1,j]+weight[1,j]*xh[1,j]*moment(a,r,m)
    return e
@njit
def _physical(q0,p0,th,gam,det,nu,sig,eta,clk,err,m,tau,coef,theta,need):
    n,K=eta.shape[:2]
    eps=tau/K;h=eps/S
    y=np.empty((n,K,2,2))
    stat=np.zeros((n,8,2))
    aux=np.zeros((n,12))
    g=np.empty(2);b=np.empty(2)
    q=np.empty(2);p=np.empty(2);r=np.empty(2);v=np.empty(2)
    tq=np.empty(2);tp=np.empty(2)
    c=np.empty((2,S));s=np.empty_like(c)
    xh=np.empty_like(c);qm=np.empty_like(c);var=np.empty_like(c)
    dq=np.empty_like(c);d0=np.empty_like(c);weight=np.empty_like(c)
    L=np.empty((4,4))
    arrays=(np.empty((4,S)),np.empty(4),np.empty((2,4)))
    # Piecewise rotating innovation basis. Two orthogonal real coordinates per mode.
    freq=np.array([1.,float(m)])
    basis=np.empty((2,2,S))
    for l in range(2):
        for j in range(S):
            ang=2*pi*freq[l]*j/S
            basis[l,0,j]=-sqrt(2./S)*sin(ang)
            basis[l,1,j]=-sqrt(2./S)*cos(ang)
    for i in range(n):
        for l in range(2):
            q[l]=q0[i,l];p[l]=p0[i,l]
            tq[l]=tp[l]=0.
            g[l]=exp(-2*gam[i,l]*h)
            b[l]=sqrt(th[i,l]*(1-g[l]**2))
        H=D=R=E=A=U=B=V=C=Z=0.
        pure=resid=exact=sensor=prior=0.
        diag=diag2=0.
        for k in range(K):
            hk=dk=ak=uk=0.
            z1=complex(q[0],-p[0])/sqrt(2.);z2=complex(q[1],-p[1])/sqrt(2.)
            for l in range(2):
                r[l]=q[l];v[l]=p[l]
                for t in range(2):y[i,k,l,t]=sig[i,l]*err[i,k,l,t]
                for j in range(S):
                    ang=2*pi*freq[l]/S+h*det[i,l]+sqrt(h)*nu[i,l]*clk[i,k,l,j]
                    c[l,j]=cos(ang);s[l,j]=sin(ang)
            for j in range(S):
                half=.5 if j==0 and k==0 else 1.
                f1=m*q[0]**(m-1)*q[1];f2=q[0]**m
                f3=m*r[0]**(m-1)*r[1];f4=r[0]**m
                for l in range(2):
                    f=f1 if l==0 else f2
                    ff=f3 if l==0 else f4
                    if j%2==0:
                        for t in range(2):
                            y[i,k,l,t]+=coef[l,t,j]*q[l]
                            if need:sensor+=coef[l,t,j]*tq[l]*err[i,k,l,t]/sig[i,l]
                    e=eta[i,k,l,j]
                    if need:
                        w=-h*half*g[l]/b[l]
                        weight[l,j]=w;qm[l,j]=r[l]
                        d=w*f;d0[l,j]=w*ff
                        hk+=d*e;dk+=d*d
                        ak+=w*ff*e;uk+=(w*ff)**2
                        pp=g[l]*(tp[l]-h*half*f)
                        tq[l],tp[l]=c[l,j]*tq[l]+s[l,j]*pp,c[l,j]*pp-s[l,j]*tq[l]
                        pp=g[l]*v[l]
                        r[l],v[l]=c[l,j]*r[l]+s[l,j]*pp,c[l,j]*pp-s[l,j]*r[l]
                    pp=g[l]*(p[l]-theta[i]*h*half*f)+b[l]*e
                    q[l],p[l]=c[l,j]*q[l]+s[l,j]*pp,c[l,j]*pp-s[l,j]*q[l]
                    if not abs(q[l])<1.e6:raise ArithmeticError('Unbounded physical path')
            if not need:continue
            bk=vk=ck=zk=0.
            for l in range(2):
                w1,w2,w3,w4=project(g[l],b[l],c[l],s[l],coef[l],sig[i,l],eta[i,k,l],
                    err[i,k,l],xh[l],qm[l],var[l],dq[l],d0[l],L,arrays)
                bk+=w1;vk+=w2;ck+=w3;zk+=w4
                f=(m*z1.conjugate()**(m-1)*z2 if l==0 else z1**m)
                resp=1j*2.**(-.5*(m+1))*f*sqrt(eps/(gam[i,l]*th[i,l]))
                er=ei=0.
                for j in range(S):
                    er+=basis[l,0,j]*eta[i,k,l,j];ei+=basis[l,1,j]*eta[i,k,l,j]
                R+=resp.real*er+resp.imag*ei
                E+=resp.real**2+resp.imag**2
            ek=exact_first(m,xh,qm,var,dq,weight)
            H+=hk;D+=dk;A+=ak;U+=uk
            B+=bk;V+=vk;C+=ck;Z+=zk;exact+=ek
            diag+=hk*hk-dk-ek*ek
            diag2+=hk*hk-dk-ek*ek-ak*ak+uk+ck*ck-zk
        if not need:continue
        physical=H*H-D
        residual=physical-A*A+U
        stat[i,0,0]=H;stat[i,0,1]=physical
        stat[i,1,0]=R;stat[i,1,1]=R*R-E
        stat[i,2,0]=H-A+B;stat[i,2,1]=residual+B*B-V
        stat[i,3,0]=H-A+C;stat[i,3,1]=residual+C*C-Z
        stat[i,4,0]=exact;stat[i,4,1]=exact*exact+diag
        stat[i,5,0]=exact;stat[i,5,1]=exact*exact+diag2
        stat[i,6,0]=sensor
        stat[i,7,0]=C;stat[i,7,1]=C*C-Z
        aux[i,0]=D;aux[i,1]=E;aux[i,2]=A;aux[i,3]=U;aux[i,4]=B;aux[i,5]=V
        aux[i,6]=C;aux[i,7]=Z;aux[i,8]=H-A;aux[i,9]=residual
        aux[i,10]=U-Z;aux[i,11]=4*C*C*(U-Z)+2*(U-Z)**2
    return y,stat,aux
def physical(data,m,tau=TAU,theta=None):
    learn=theta is None
    if learn:theta=0.
    t=np.asarray(np.broadcast_to(theta,(len(data[0]),)),dtype=float).copy()
    y,stat,aux=_physical(*data,m,tau,quadrature(m),t,learn)
    if not np.isfinite(y).all() or not np.isfinite(stat).all():raise ArithmeticError('Nonfinite outputs')
    stat[:,6,1]=np.nan
    return y[...,0]+1j*y[...,1],stat,aux
def averaged(data,m,tau=TAU):
    q,p,th,gam,det,speed,sigma,e,c,err=data
    n,K=e.shape[:2];eps=tau/K;h=eps/S
    V=np.exp(2j*np.pi*np.array([1,m])[:,None]*np.arange(S)/S)
    z=(q-1j*p)/np.sqrt(2.)
    out=np.empty((n,K,2),complex)
    H=np.zeros(n);D=np.zeros(n)
    amp=np.sqrt(eps*gam*th)
    shape=1.+(-gam+1j*det)*eps
    for k in range(K):
        clock=np.cumsum(c[:,k]*speed[...,None]*np.sqrt(h),axis=-1)
        phase=np.exp(1j*np.concatenate([np.zeros((n,2,1)),clock[:,:,:-1]],axis=2)[:,:,::2])
        v=V[None,:,::2]
        out[:,k]=(2./P)*np.sum((v*phase*z[...,None]).real*v.conj(),axis=-1)+sigma*(err[:,k,:,0]+1j*err[:,k,:,1])
        R=1j*2**(-.5*(m+1))*np.column_stack([m*z[:,0].conj()**(m-1)*z[:,1],z[:,0]**m])
        xi=np.sum(-1j*np.sqrt(2./S)*V.conj()*e[:,k],axis=-1)
        a=eps*R/amp
        H+=np.sum((a.conj()*xi).real,axis=1)
        D+=np.sum(np.abs(a)**2,axis=1)
        z=np.exp(1j*clock[:,:,-1])*(shape*z+amp*xi)
    return out,np.column_stack([H,H**2-D]),D
def batch(n,K,m,seed,tau=TAU,clock='mix',theta=None,block=256):
    values=[];a=[]
    for j in range(0,n,block):
        v=draws(min(block,n-j),K,m,seed+j//block,tau,clock)
        t=None if theta is None else np.broadcast_to(theta,(n,))[j:j+block]
        values.append(physical(v,m,tau,t))
        if t is None:a.append(averaged(v,m,tau))
    x=tuple(np.concatenate(z)for z in zip(*values))
    if theta is not None:return x[0]
    return (*x,*(np.concatenate(z)for z in zip(*a)))
