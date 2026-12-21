"""Exact simulator score labels at nonzero force via Gaussian Stein equations.
θ is the actual slow coupling. The known deterministic map z -> θ is external.
"""
from period_shift import *
@njit
def _moment(k,x):
    return x[k] if k>=0 else 0.
@njit
def _expect(k,x,u,c):
    if k<0:return 0.
    if k==0:return u
    return x[k]*u+k*c*x[k-1]
@njit
def _grad(m,a,b,x,y,u,v,r,s,c,theta,mom):
    # Gradients of H_0 - θ D in the affine null coordinates (q,u).
    # The expectation is over a Gaussian with moments r,s,c=var(q1),var(q2),cov(q1,u1).
    mom[0]=1.;mom[1]=x
    for l in range(2,2*m+1):mom[l]=x*mom[l-1]+(l-1)*r*mom[l-2]
    J=_expect(m-1,mom,u,c)
    F=a*a*mom[2*m-2]*(y*y+s)
    G=b*b*mom[2*m]
    H=a*J*y+b*mom[m]*v
    q1=(m-1)*a*_expect(m-2,mom,u,c)*y+m*b*mom[m-1]*v
    q1-=theta*((2*m-2)*a*a*_moment(2*m-3,mom)*(y*y+s)+2*m*b*b*mom[2*m-1])
    q2=a*J-2*theta*a*a*mom[2*m-2]*y
    u1=a*mom[m-1]*y;u2=b*mom[m]
    return H,F+G,q1,q2,u1,u2
@njit
def _vectors(m,tau,th,gam,theta,q,u,qh,uh,var,cv,qd,ud):
    n,K=q.shape[:2];h=tau/(K*S)
    f=np.empty((n,6));A=np.empty_like(q);B=np.empty_like(q);P=np.empty_like(q);T=np.empty_like(q)
    pts=np.array([.5-sqrt(.15),.5,.5+sqrt(.15)])
    wt=np.array([5./18,4./9,5./18])
    mom=np.empty(7)
    for i in range(n):
        g=exp(-2*gam[i,0]*h);a0=-m*h*g/sqrt(th[i,0]*(1.-g*g))
        g=exp(-2*gam[i,1]*h);b0=-h*g/sqrt(th[i,1]*(1.-g*g))
        t=theta[i]
        H=D=H0=D0=dot=norm=0.
        for k in range(K):
            for j in range(S):
                half=.5 if k==0 and j==0 else 1.
                a=half*a0;b=half*b0
                x=q[i,k,0,j];y=q[i,k,1,j];p=u[i,k,0,j];v=u[i,k,1,j]
                X=qh[i,k,0,j];Y=qh[i,k,1,j];R=uh[i,k,0,j];W=uh[i,k,1,j]
                r=var[i,k,0,j];s=var[i,k,1,j];c=cv[i,k,0,j]
                h0,d0,xp,yp,pp,vp=_grad(m,a,b,x,y,p,v,0.,0.,0.,t*.5,mom)
                H+=h0;D+=d0
                P[i,k,0,j]=t*xp;P[i,k,1,j]=t*yp;T[i,k,0,j]=t*pp;T[i,k,1,j]=t*vp
                dot+=t*(xp*qd[i,k,0,j]+yp*qd[i,k,1,j]+pp*ud[i,k,0,j]+vp*ud[i,k,1,j])
                pr=_grad(m,a,b,X,Y,R,W,r,s,c,t,mom)
                H0+=pr[0];D0+=pr[1]
                ex=ey=ep=ev=0.
                for l in range(3):
                    z=pts[l];d=1.-z*z
                    z0,z1,hx,hy,hp,hv=_grad(m,a,b,X+z*(x-X),Y+z*(y-Y),R+z*(p-R),W+z*(v-W),
                                            d*r,d*s,d*c,t,mom)
                    ex+=wt[l]*hx;ey+=wt[l]*hy;ep+=wt[l]*hp;ev+=wt[l]*hv
                A[i,k,0,j]=ex;A[i,k,1,j]=ey;B[i,k,0,j]=ep;B[i,k,1,j]=ev
                norm+=abs(ex)+abs(ey)+abs(ep)+abs(ev)
        f[i,0]=H;f[i,1]=D;f[i,2]=H0;f[i,3]=D0;f[i,4]=dot;f[i,5]=norm
    return f,A,B,P,T
def components(data,m,theta,f,tau=TAU):
    t=np.asarray(np.broadcast_to(theta,(len(data[0]),)),dtype=float).copy()
    return _vectors(m,tau,data[2],data[3],t,f.q,f.u,f.qhat,f.uhat,f.varq,f.covqu,f.qdot,f.udot)
def labels(data,m,theta,tau=TAU,velocity='smooth'):
    import period_flow_kernel as pf
    t=np.asarray(np.broadcast_to(theta,(len(data[0]),)),dtype=float).copy()
    y=physical(data,m,tau,theta=t)[0]
    if velocity=='smooth':x=smooth(data,y,tau)
    elif velocity=='center':x=y
    elif velocity=='none':x=np.zeros_like(y)
    elif velocity=='lagged':x=lagged(data,y,tau)
    else:raise KeyError(velocity)
    v=direction(x,data,m,tau)
    f=pf.fields(data,m,t,v,tau=tau)
    assert np.max(abs(y-f.y))<1.e-8
    w,A,B,P,T=components(data,m,t,f,tau)
    H,D,H0,D0,phi,_=w.T
    thermal=pf.covariance(f,(A,B),(P,T))
    shift=clock_stats(data,v)[0]-f.ell-phi
    raw=H-t*D
    heat=H0-t*D0+thermal
    return y,dict(path=raw,heat=heat,clock=raw+shift,flow=heat+shift,
        frozen=H0-t*D0,miss=H0-t*D0+shift+phi,D=D,thermal=thermal,clock_extra=phi)
def prior(z,amp):
    a=np.tanh(z)
    return amp*a,amp*(1.-a**2)
