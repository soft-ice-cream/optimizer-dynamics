"""Development experiment: suppress the residual tangent score gradient.

The correction is deterministic on each observation fibre. This is essential
for exact unbiasedness. The frozen tangent Jacobian is only used to select
directions, while the Stein score uses the true finite-coupling Jacobian.
"""
from common import np
from numba import njit
from period_core import TAU,S
from period_flow_fast import _project,_apply,_adjoint,_dot,_terms

@njit
def _q(v,x,g,b,co,si):
    # Q v, in thermal order. v includes sensor rows which do not affect q.
    for l in range(2):
        q=p=0.
        for k in range(co.shape[0]):
            for j in range(S):
                i=2*(k*S+j)+l
                c=co[k,l,j];s=si[k,l,j]
                x[i]=q
                u=g[l]*p+b[l]*v[i]
                q,p=c*q+s*u,c*u-s*q

@njit
def _add_qadj(v,out,g,b,co,si):
    for l in range(2):
        q=p=0.
        for k in range(co.shape[0]-1,-1,-1):
            for j in range(S-1,-1,-1):
                i=2*(k*S+j)+l
                c=co[k,l,j];s=si[k,l,j]
                h=s*q+c*p
                out[i]+=b[l]*h
                q,p=c*q-s*p+v[i],g[l]*h

@njit
def _add_qadjdot(v,out,g,b,co,si,omega):
    # d/dc (Q.T v) with v held fixed.
    for l in range(2):
        q=p=x=y=0.
        for k in range(co.shape[0]-1,-1,-1):
            for j in range(S-1,-1,-1):
                i=2*(k*S+j)+l
                c=co[k,l,j];s=si[k,l,j];w=omega[k,l,j]
                a=c*q-s*p;d=s*q+c*p
                z=s*x+c*y+w*a
                out[i]+=b[l]*z
                x,y=c*x-s*y-w*d,g[l]*z
                q,p=a+v[i],g[l]*d

@njit
def _totransport(v,qd,ud,g,b,sig,C,co,si,cache,omega,tmp,aux,innov):
    # Add T v to du and (Q'+Q T) v to dq, T=-A.T G^-1 A'.
    K=co.shape[0]
    tmp.fill(0.)
    for l in range(2):
        q=p=x=y=0.
        for k in range(K):
            r=t=0.
            for j in range(S):
                i=2*(k*S+j)+l
                c=co[k,l,j];s=si[k,l,j];w=omega[k,l,j]
                qd[i]+=x
                r+=C[l,0,j]*x;t+=C[l,1,j]*x
                h=g[l]*p+b[l]*v[i]
                q,p=c*q+s*h,c*h-s*q
                x,y=c*x+s*g[l]*y+w*p,c*g[l]*y-s*x-w*q
            offset=2*K*S+4*k+2*l
            tmp[offset]=r/sig[l];tmp[offset+1]=t/sig[l]
    _project(tmp,g,b,sig,C,co,si,cache,innov)
    _q(tmp,aux,g,b,co,si)
    for i in range(2*K*S):
        ud[i]+=tmp[i]
        qd[i]+=aux[i]

@njit
def _force(m,x,d,G,a,b):
    for j in range(G.shape[0]):
        k=.5 if j==0 else 1.
        u,v,r,s,t=_terms(m,x[2*j],x[2*j+1],0.,a*k,b*k)
        d[2*j]=u;d[2*j+1]=v
        G[j,0]=r;G[j,1]=s;G[j,2]=t
    for j in range(2*G.shape[0],len(d)):d[j]=0.

@njit
def _all(m,h,t,g,b,C,co,si,cache,xi,eta,sig,q,u,qhat,uhat,ehat,cov,qdot,udot,omega,
         centers,with_clock):
    n,K=xi.shape[:2];N=K*S;M=2*N+4*K
    out=np.empty((n,centers+1,4))
    innov=np.empty((K,2))
    real=np.empty(M);noise=np.empty(M);mu=np.empty(M)
    qbar=np.empty(M);qact=np.empty(M);xh=np.empty(M)
    G=np.empty((N,3));F=np.empty((N,3))
    w=np.empty(M);aux=np.empty(M);tmp=np.empty(M);work=np.empty(M)
    dir0=np.empty(M);dir1=np.empty(M);dd=np.empty(M)
    qd=np.empty(M);ud=np.empty(M);r=np.empty(M);z=np.empty(M)
    a0=np.empty(M);a1=np.empty(M);a2=np.empty(M)
    qsite=np.empty(M);dqsite=np.empty(M)
    for i in range(n):
        aa=-h*m*g[i,0]/b[i,0];bb=-h*g[i,1]/b[i,1]
        for k in range(K):
            for l in range(2):
                for j in range(S):
                    pos=2*(k*S+j)+l
                    real[pos]=u[i,k,l,j]
                    noise[pos]=xi[i,k,l,j]
                    mu[pos]=uhat[i,k,l,j]
                    qbar[pos]=qhat[i,k,l,j]
                    qact[pos]=q[i,k,l,j]
                for j in range(2):
                    pos=2*N+4*k+2*l+j
                    real[pos]=eta[i,k,l,j];noise[pos]=eta[i,k,l,j]
                    mu[pos]=ehat[i,k,l,j]
        _force(m,qact,tmp,G,aa,bb)
        z.fill(0.)
        for iteration in range(centers+1):
            # U*=mu+z, xh=q(U*). Each optional step is a projected
            # Gauss-Newton update towards the physical posterior mode.
            _q(z,xh,g[i],b[i],co[i],si[i])
            for j in range(2*N):xh[j]+=qbar[j]
            _force(m,xh,dd,F,aa,bb)
            for j in range(M):
                r[j]=mu[j]+z[j]-t[i]*dd[j]
                w[j]=dd[j]
            _project(w,g[i],b[i],sig[i],C,co[i],si[i],cache[i],innov)
            _apply(w,tmp,F,t[i],g[i],b[i],co[i],si[i])
            for j in range(M):tmp[j]=dd[j]-tmp[j]
            _adjoint(tmp,dir0,F,t[i],g[i],b[i],co[i],si[i])
            _q(w,a0,g[i],b[i],co[i],si[i])
            # a1=Pi(d+J.T r), a2=r-Pi B.T r=mu-theta*d+theta*a1.
            _adjoint(r,a1,F,-1.,g[i],b[i],co[i],si[i])
            for j in range(M):a1[j]+=dd[j]-r[j]
            _project(a1,g[i],b[i],sig[i],C,co[i],si[i],cache[i],innov)
            for j in range(M):a2[j]=mu[j]-t[i]*dd[j]+t[i]*a1[j]
            if with_clock:
                # Udot is affine on the fibre. Evaluate it at U*=mu+z via
                # the derivative at the initial point and the linear shift.
                for k in range(K):
                    for l in range(2):
                        for j in range(S):
                            pos=2*(k*S+j)+l
                            qd[pos]=qdot[i,k,l,j];ud[pos]=udot[i,k,l,j]
                for j in range(M):work[j]=mu[j]+z[j]-real[j]
                _totransport(work,qd,ud,g[i],b[i],sig[i],C,co[i],si[i],cache[i],omega[i],
                             tmp,aux,innov)
            for j in range(N):
                k=j//S;ind=j%S
                p=2*j;l=p+1
                x=xh[p];y=xh[l]
                half=.5 if j==0 else 1.
                c=cov[i,k,0,ind]
                xx=2*aa*half*y if m==3 else 0.
                xy=(m-1)*aa*half*(x if m==3 else 1.)
                bx=m*(m-1)*bb*half*(x if m==3 else 1.)
                rxx=xx*r[p]+bx*r[l];rxy=xy*r[p]
                qsite[p]=F[j,0]*a2[p]+F[j,2]*a2[l]+t[i]*(rxx*a0[p]+rxy*a0[l])+xx*c
                qsite[l]=F[j,1]*a2[p]+t[i]*rxy*a0[p]+xy*c
                if with_clock:
                    # grad phi = Q.T (F.T ud + H_r qd) + B.T F qd
                    #          + Q'.T (F.T r - C.T (A A.T)^-1 A (d+J.T r)).
                    tmp[p]=F[j,0]*qd[p]+F[j,1]*qd[l]
                    tmp[l]=F[j,2]*qd[p]
                    work[p]=F[j,0]*ud[p]+F[j,2]*ud[l]+rxx*qd[p]+rxy*qd[l]
                    work[l]=F[j,1]*ud[p]+rxy*qd[p]
                    pos=2*N+4*k
                    dqsite[p]=F[j,0]*r[p]+F[j,2]*r[l]+(C[0,0,ind]*a1[pos]+C[0,1,ind]*a1[pos+1])/sig[i,0]
                    dqsite[l]=F[j,1]*r[p]+(C[1,0,ind]*a1[pos+2]+C[1,1,ind]*a1[pos+3])/sig[i,1]
            _add_qadj(qsite,dir0,g[i],b[i],co[i],si[i])
            if with_clock:
                for j in range(2*N,M):tmp[j]=0.
                _adjoint(tmp,dir1,F,t[i],g[i],b[i],co[i],si[i])
                _add_qadj(work,dir1,g[i],b[i],co[i],si[i])
                _add_qadjdot(dqsite,dir1,g[i],b[i],co[i],si[i],omega[i])
                for j in range(M):dir1[j]=dir0[j]-t[i]*dir1[j]
            for index in range(2 if with_clock else 1):
                v=dir0 if index==0 else dir1
                _project(v,g[i],b[i],sig[i],C,co[i],si[i],cache[i],innov)
                _apply(v,tmp,F,t[i],g[i],b[i],co[i],si[i])
                sq=_dot(v,v)
                alpha=sq/_dot(tmp,tmp) if sq>1.e-25 else 0.
                _apply(v,tmp,G,t[i],g[i],b[i],co[i],si[i])
                out[i,iteration,index]=-alpha*_dot(noise,tmp)
                out[i,iteration,index+2]=sq
            if not with_clock:
                out[i,iteration,1]=0.;out[i,iteration,3]=0.
            if iteration<centers:
                for j in range(M):work[j]=a2[j]-r[j]
                _apply(work,tmp,F,t[i],g[i],b[i],co[i],si[i])
                sq=_dot(work,work)
                alpha=sq/_dot(tmp,tmp) if sq>1.e-25 else 0.
                for j in range(M):z[j]+=alpha*work[j]
    return out

def correction(data,m,theta,f,vel,tau=TAU,centers=1,with_clock=True):
    """Score corrections and tangent gradient norms at up to centers MAP steps.

    out[:,j,0] adjusts force, out[:,j,1] adjusts force_clock, and columns
    2 and 3 give the squared norms before the scalar preconditioner.
    """
    if not isinstance(centers,(int,np.integer)) or centers<0:raise ValueError('Expected nonnegative centers')
    h=(float(tau)/f.q.shape[1])/S
    t=np.asarray(np.broadcast_to(theta,(len(data[0]),)),dtype=float).copy()
    om=np.ascontiguousarray(vel*(np.sqrt(h)*data[5])[:,None,:,None])
    ans=_all(int(m),h,t,*f._cache,data[7],f.eta,data[6],f.q,f.u,f.qhat,f.uhat,f.etahat,
              f.covqu,f.qdot,f.udot,om,int(centers),bool(with_clock))
    if not np.isfinite(ans).all():raise ArithmeticError('Nonfinite tangent optimization')
    return ans
