"""Physical generator with a bounded coupling potential and exact local force score.
The oscillator itself and all sensor and heat distributions are unchanged.
"""
from period_shift import *
RADIUS=4.
@njit
def sat(x):
    t=abs(x)-RADIUS
    if t<=0.:return x,1.,0.,0.
    s=1. if x>0. else -1.
    r=1./(1.+t**4)
    p=r**.25
    return s*(RADIUS+t*p),r*p,-5.*s*t**3*r*r*p,(-15.*t*t*r*r+45.*t**6*r**3)*p
@njit
def derivatives(q,r,m):
    """Partial derivatives V1,V2,V11,V12,V22,V111,V112,V122,V222."""
    x,x1,x2,x3=sat(q);y,y1,y2,y3=sat(r)
    p=x**m
    a=m*x**(m-1)
    b=m*(m-1)*x**max(0,m-2)
    c=m*(m-1)*(m-2)*x**max(0,m-3)
    d=a*x1
    dd=b*x1*x1+a*x2
    ddd=c*x1**3+3.*b*x1*x2+a*x3
    return d*y,p*y1,dd*y,d*y1,p*y2,ddd*y,dd*y1,d*y2,p*y3
@njit
def _simulate(q0,p0,th,gam,det,nu,sig,e,clk,err,m,tau,theta,coef):
    n,K=e.shape[:2]
    h=tau/(K*S)
    q=np.empty_like(e);u=np.empty_like(e);y=np.empty((n,K,2),np.complex128)
    x=np.empty(2);v=np.empty(2);g=np.empty(2);b=np.empty(2)
    for i in range(n):
        for l in range(2):
            x[l]=q0[i,l];v[l]=p0[i,l]
            g[l]=exp(-2*gam[i,l]*h);b[l]=sqrt(th[i,l]*(1.-g[l]*g[l]))
        for k in range(K):
            for l in range(2):
                y[i,k,l]=sig[i,l]*complex(err[i,k,l,0],err[i,k,l,1])
            for j in range(S):
                d=derivatives(x[0],x[1],m)
                for l in range(2):
                    y[i,k,l]+=complex(coef[l,0,j],coef[l,1,j])*x[l]
                    q[i,k,l,j]=x[l]
                    w=-h*(.5 if k==0 and j==0 else 1.)*g[l]/b[l]
                    uu=e[i,k,l,j]+theta[i]*w*d[l]
                    u[i,k,l,j]=uu
                    a=2*pi*(1 if l==0 else m)/S+h*det[i,l]+sqrt(h)*nu[i,l]*clk[i,k,l,j]
                    c=cos(a);s=sin(a)
                    pm=g[l]*v[l]+b[l]*uu
                    x[l],v[l]=c*x[l]+s*pm,c*pm-s*x[l]
    return y,q,u
def simulate(data,m,theta,tau=TAU):
    if len(data)!=10 or m not in (1,2,3)or not np.isfinite(tau)or tau<=0:raise ValueError('Bad parameters')
    t=np.asarray(np.broadcast_to(theta,(len(data[0]),)),dtype=float).copy()
    n,K,*rest=data[7].shape
    shapes=[(n,2)]*7+[(n,K,2,S)]*2+[(n,K,2,2)]
    if any(a.shape!=dim or not np.isfinite(a).all() for a,dim in zip(data,shapes)):raise ValueError('Bad inputs')
    if min(n,K)<=0 or any(np.min(data[k])<=0 for k in (2,3,6)):raise ValueError('Need positive noise and thermal parameters')
    y,q,u=_simulate(*data,m,tau,t,quadrature(m))
    if not all(np.isfinite(a).all() for a in (y,q,u)):raise ArithmeticError('Nonfinite bounded simulation')
    return y,q,u
@njit
def _local(th,gam,xi,theta,q,u,uh,cov,qd,ud,m,tau):
    n,K=xi.shape[:2]
    h=tau/(K*S)
    d=np.empty_like(xi);adj=np.empty_like(xi)
    raw=np.zeros(n);control=np.zeros(n);change=np.zeros(n)
    for i in range(n):
        g1=exp(-2*gam[i,0]*h);g2=exp(-2*gam[i,1]*h)
        a=-h*g1/sqrt(th[i,0]*(1.-g1*g1))
        b=-h*g2/sqrt(th[i,1]*(1.-g2*g2))
        for k in range(K):
            for j in range(S):
                half=.5 if k==0 and j==0 else 1.
                F=derivatives(q[i,k,0,j],q[i,k,1,j],m)
                f=a*half;g=b*half
                e1=xi[i,k,0,j];e2=xi[i,k,1,j]
                d[i,k,0,j]=f*F[0];d[i,k,1,j]=g*F[1]
                adj[i,k,0,j]=f*e1*F[2]+g*e2*F[3]
                adj[i,k,1,j]=f*e1*F[3]+g*e2*F[4]
                control[i]+=f*cov[i,k,0,j]*F[2]+g*cov[i,k,1,j]*F[4]
                for l in range(2):
                    w=d[i,k,l,j]
                    raw[i]+=xi[i,k,l,j]*w
                    control[i]-=(u[i,k,l,j]-uh[i,k,l,j])*w
                    change[i]+=theta[i]*(ud[i,k,l,j]*w+qd[i,k,l,j]*adj[i,k,l,j])
    return raw,control,change,d,adj
def labels(data,m,theta,tau=TAU):
    import period_flow_kernel as pf
    t=np.broadcast_to(theta,(len(data[0]),)).astype(float).copy()
    y,q,u=simulate(data,m,t,tau)
    v=direction(smooth(data,y,tau),data,m,tau)
    # Null affine representation, even outside the unmodified region.
    flat=data[:7]+(u,)+data[8:]
    f=pf.fields(flat,m,0.,v,tau)
    if max(abs(y-f.y).max(),abs(f.q-q).max())>1.e-8:raise ArithmeticError('Incorrect null chart')
    raw,center,extra,d,adj=_local(data[2],data[3],data[7],t,q,u,f.uhat,f.covqu,f.qdot,f.udot,m,tau)
    proj=pf.covariance(f,(np.zeros_like(d),d),(adj,d))
    heat=raw+center+t*proj
    clock=clock_stats(data,v)[0]-f.ell-extra
    return y,dict(path=raw,force=heat,clock=raw+clock,force_clock=heat+clock),abs(q).max((1,2,3))
