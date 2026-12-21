"""Minimum-norm tangent labels on the true physical period_core simulator.
The tangent state is [q1,p1,q2,p2, Re Y1, Im Y1, Re Y2, Im Y2].
Each sample has a distinct linearization. No assumed nonlinear Gaussian posterior.

generate(data,m,theta,tau=.72,mode="smooth") -> complex observations, score
diagnostics(...) -> observations, dictionary of score terms
modes: heat / smooth / lagged / center / all
Independent measurement errors are always included in the control.
"""
from math import sqrt,sin,cos,exp,pi,log
import numpy as np
from numba import njit
from period_core import S,TAU,quadrature,draws,physical
from period_shift import mask,smooth,lagged,velocity

COLUMNS=("score","path","thermal","sensor","clock","log_volume","curvature",
         "energy","clock_energy","logdet","norm_error","constraint_error")


@njit(inline="always")
def _force(m,x,y):
    # f1, f2, df1/dx, df1/dy=df2/dx, dxx f1, dxy f1=dxx f2
    if m==1:return y,x,0.,1.,0.,0.
    if m==2:return 2*x*y,x*x,2*y,2*x,0.,2.
    return 3*x*x*y,x*x*x,6*x*y,3*x*x,6*y,6*x


@njit(inline="always")
def _dot4(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3]


@njit(inline="always")
def _filter(T,G,coef,j,source,mean,C,FC,prior,post,qq,M0,M1,newmean):
    # F = [[T,0],[measurement coeff,I]]. Noise rows [G;0].
    # Store the four columns of F C needed by all directional contractions.
    for r in range(4):
        M0[r]=mean[r]
        newmean[r]=_dot4(T[r],mean)+source[r]
        h=coef[r//2,r%2,j]
        q=r-r%2
        newmean[4+r]=mean[4+r]+h*mean[q]
        for l in range(8):
            FC[r,l]=(T[r,0]*C[0,l]+T[r,1]*C[1,l]+T[r,2]*C[2,l]+T[r,3]*C[3,l])
            FC[4+r,l]=C[4+r,l]+h*C[q,l]
    qq[0]=C[0,0];qq[1]=C[0,2];qq[2]=C[2,2]
    for r in range(8):
        mean[r]=newmean[r]
        for l in range(4):prior[r,l]=FC[r,l]
    for r in range(4):
        M1[r]=newmean[r]
        for l in range(r+1):
            z=_dot4(T[r],FC[l])+_dot4(G[r],G[l])
            C[r,l]=C[l,r]=z
        for l in range(4,8):
            z=_dot4(T[r],FC[l])
            C[r,l]=C[l,r]=z
    for r in range(4,8):
        h=coef[(r-4)//2,r%2,j]
        q=r-4-r%2
        for l in range(4,r+1):
            z=FC[l,r]+h*FC[l,q]
            C[r,l]=C[l,r]=z
    for r in range(4):
        for l in range(8):post[r,l]=C[r,l]


@njit
def _observe(C,mean,sig,inv,gain,innov,L,W):
    # inv=S^-1. S is the 4x4 innovation covariance.
    # innov=S^-1 r, gain=C_xz S^-1.
    ld=en=0.
    for r in range(4):
        for l in range(r+1):
            s=C[4+r,4+l]
            if r==l:s+=sig[r//2]**2
            for k in range(l):s-=L[r,k]*L[l,k]
            if r==l:
                if not s>0.:raise ArithmeticError("Nonpositive tangent innovation")
                L[r,l]=sqrt(s)
                ld+=log(s)
            else:L[r,l]=s/L[l,l]
    for r in range(4):
        for l in range(r+1):
            a=1. if r==l else 0.
            for k in range(l,r):a-=L[r,k]*W[k,l]
            W[r,l]=a/L[r,r]
    for r in range(4):
        for l in range(r+1):
            a=0.
            for k in range(r,4):a+=W[k,r]*W[k,l]
            inv[r,l]=inv[l,r]=a
    for r in range(4):
        innov[r]=_dot4(inv[r],mean[4:])
        en+=innov[r]*mean[4+r]
        for l in range(4):
            gain[r,l]=_dot4(C[r,4:],inv[l])
    for r in range(4):
        mean[r]-=_dot4(gain[r],mean[4:])
        for l in range(r+1):
            a=C[r,l]-_dot4(gain[r],C[l,4:])
            C[r,l]=C[l,r]=a
    for r in range(4):
        mean[4+r]=0.
        for l in range(8):C[4+r,l]=C[l,4+r]=0.
    return ld,en


@njit
def _observe_reverse(lam,N,inv,gain,innov,sig,err,post,M1):
    # Reverse derivatives of r^T S^{-1} r / 2 and log det A / 2.
    sensor=en=res=0.
    for r in range(4):
        a=innov[r]
        for i in range(4):a-=gain[i,r]*lam[i]
        lam[4+r]=a
        w=sig[r//2]*a
        sensor+=w*err[r//2,r%2]
        en+=w*w
        for l in range(4):
            g=0.
            for i in range(4):g-=N[l,i]*gain[i,r]
            N[l,4+r]=N[4+r,l]=g
    for r in range(4):
        for l in range(r+1):
            a=inv[r,l]
            for i in range(4):a-=gain[i,r]*N[i,4+l]
            N[4+r,4+l]=N[4+l,4+r]=a
        # Reconstruct r - C_zx lambda_x - (C_zz+Sigma^2) lambda_z.
        # The saved pre-reset observation rows contain C_zx, C_zz.
        a=M1[4+r]-sig[r//2]**2*lam[4+r]
        for i in range(8):a-=post[4+r,i]*lam[i]
        res=max(res,abs(a))
    return sensor,en,res


@njit(inline="always")
def _pull(T,coef,j,lam,N,H,d):
    # N <- F^T N F. The lower-right block is unchanged.
    for l in range(4):
        h0=coef[l//2,0,j] if l%2==0 else 0.
        h1=coef[l//2,1,j] if l%2==0 else 0.
        b=4+(l-l%2)
        d[l]=(T[0,l]*lam[0]+T[1,l]*lam[1]+T[2,l]*lam[2]+T[3,l]*lam[3]
              +h0*lam[b]+h1*lam[b+1])
        for r in range(8):
            H[r,l]=(N[r,0]*T[0,l]+N[r,1]*T[1,l]+N[r,2]*T[2,l]+N[r,3]*T[3,l]+
                    N[r,b]*h0+N[r,b+1]*h1)
    for r in range(4):
        lam[r]=d[r]
        h0=coef[r//2,0,j] if r%2==0 else 0.
        h1=coef[r//2,1,j] if r%2==0 else 0.
        b=4+(r-r%2)
        for l in range(r+1):
            a=(T[0,r]*H[0,l]+T[1,r]*H[1,l]+T[2,r]*H[2,l]+T[3,r]*H[3,l]+
               h0*H[b,l]+h1*H[b+1,l])
            N[r,l]=N[l,r]=a
        for l in range(4,8):N[l,r]=N[r,l]=H[l,r]

@njit
def _reverse_step(T,G,prior,post,qq,M0,M1,lam,N,NG,NF,sm,sm_next,W,
                  m,theta,a,b,kappa,wh,step_state,angles,clock,v,xi,
                  shared,all_sources):
    # "prior" = (F C)[:,0:4]. "post" = C_new[0:4,:].
    for r in range(4):
        z=M0[r];y=M1[r]
        for j in range(8):
            z-=prior[j,r]*lam[j]
            y-=post[r,j]*lam[j]
        sm[r]=z;sm_next[r]=y
        W[r]=(G[0,r]*lam[0]+G[1,r]*lam[1]+G[2,r]*lam[2]+G[3,r]*lam[3])
    for r in range(8):
        for l in range(4):
            if r<4 or l%2==0:
                z=0.
                for j in range(8):z+=N[r,j]*prior[j,l]
                NF[r,l]=z
            if all_sources or (r<4 and l<2):
                NG[r,l]=(N[r,0]*G[0,l]+N[r,1]*G[1,l]+N[r,2]*G[2,l]+N[r,3]*G[3,l])
    # Vqq is the current smoothed 2x2 covariance of tangent displacements.
    v00=qq[0];v02=qq[1];v22=qq[2]
    for r in range(8):
        v00-=prior[r,0]*NF[r,0]
        v02-=prior[r,0]*NF[r,2]
        v22-=prior[r,2]*NF[r,2]
    f0,f1,p00,p02,p000,p002=_force(m,step_state[0],step_state[1])
    thermal=clock_dot=clock_norm=volume=curvature=0.
    energy=W[0]**2+W[1]**2+W[2]**2+W[3]**2
    for l in range(2):
        u=2*l
        t=u+1
        ic=2 if shared else 2+l
        vel=W[ic] if all_sources else v[l]
        if not shared or l==0:
            clock_dot+=clock[l]*vel
            clock_norm+=vel*vel
        thermal+=xi[l]*W[l]
        co=angles[u];si=angles[t]
        # Derivative of force tangent w.r.t. theta and smoothed path.
        if l==0:
            j0=p00+theta*(p000*sm[0]+p002*sm[2])
            j1=p02+theta*p002*sm[0]
            lap=p000*v00+2.*p002*v02
        else:
            j0=p02+theta*p002*sm[0]
            j1=0.
            lap=p002*v00
        volume-=a[l]*wh*(j0*(si*NF[u,0]+co*NF[t,0])+j1*(si*NF[u,2]+co*NF[t,2]))
        curvature-=a[l]*wh*theta*lap*(si*lam[u]+co*lam[t])
        # Rotation is [[cos,sin],[-sin,cos]], angle derivative is J times output.
        da=-kappa[l]*vel
        for r in range(4):volume+=da*(T[t,r]*NF[u,r]-T[u,r]*NF[t,r])
        volume+=da*b[l]*(co*NG[u,l]-si*NG[t,l])
        if all_sources:
            volume+=kappa[l]*(sm_next[t]*NG[u,ic]-sm_next[u]*NG[t,ic])
            # Use V(x_new,clock), which already includes the clock displacement.
            # Thus H:V = 2*kappa*J V(x_new,clock)+kappa^2*x_new*V(clock).
            c0=G[u,ic];c1=G[t,ic]
            for r in range(8):
                c0-=post[u,r]*NG[r,ic]
                c1-=post[t,r]*NG[r,ic]
            vc=1.
            for r in range(4):vc-=G[r,ic]*NG[r,ic]
            curvature+=2.*kappa[l]*(lam[u]*c1-lam[t]*c0)
            curvature+=kappa[l]**2*vc*(lam[u]*step_state[2+u]+lam[t]*step_state[2+t])
    return thermal,clock_dot,clock_norm,energy,volume,curvature


@njit
def _kernel(q,p,temp,gamma,det,nu,sig,xi,clk,err,m,tau,theta,shared,v,all_sources,coef):
    n,K=xi.shape[:2];steps=K*S
    h=tau/steps
    out=np.empty((n,12))
    Tstore=np.empty((steps,4,4));Gstore=np.empty((steps,4,4))
    prior=np.empty((steps,8,4));post=np.empty((steps,4,8));qq=np.empty((steps,3))
    M0=np.empty((steps,4));M1=np.empty((steps,4))
    limits=np.empty((K,8,8));margins=np.empty((K,8))
    saved=np.empty((steps,6));angles=np.empty((steps,4))
    inv=np.empty((K,4,4));gain=np.empty((K,4,4));innov=np.empty((K,4))
    C=np.empty((8,8));mean=np.empty(8);newmean=np.empty(8)
    FC=np.empty((8,8));L=np.empty((4,4));LI=np.empty((4,4))
    x=np.empty(4);a=np.empty(2);b=np.empty(2);kappa=np.empty(2);omega=np.empty(2)
    source=np.empty(4);sm=np.empty(4);sm_next=np.empty(4);W=np.empty(4)
    lam=np.empty(8);N=np.empty((8,8));NG=np.empty((8,4));NF=np.empty((8,4))
    for i in range(n):
        th=theta[i];share=shared[i]
        for l in range(2):
            x[2*l]=q[i,l];x[2*l+1]=p[i,l]
            a[l]=exp(-2.*gamma[i,l]*h)
            b[l]=sqrt(temp[i,l]*(1.-a[l]*a[l]))
            kappa[l]=sqrt(h)*nu[i,l]
            omega[l]=2*pi*(m if l else 1.)/S+det[i,l]*h
        C.fill(0.);mean.fill(0.)
        ld=target=path=0.
        for k in range(K):
            for j in range(S):
                it=k*S+j
                wh=.5*h if it==0 else h
                T=Tstore[it];G=Gstore[it]
                T.fill(0.);G.fill(0.)
                saved[it,0]=x[0];saved[it,1]=x[2]
                f0,f1,d0,d1,_,_=_force(m,x[0],x[2])
                for l in range(2):
                    u=2*l;w=u+1
                    force=f1 if l else f0
                    t=omega[l]+kappa[l]*clk[i,k,l,j]
                    co=cos(t);si=sin(t)
                    angles[it,u]=co;angles[it,w]=si
                    pp=a[l]*(x[w]-th*wh*force)+b[l]*xi[i,k,l,j]
                    x[u],x[w]=co*x[u]+si*pp,co*pp-si*x[u]
                    saved[it,2+u]=x[u];saved[it,2+w]=x[w]
                    if not abs(x[u])<1.e6:raise ArithmeticError("unbounded physical trajectory")
                    j0=-a[l]*th*wh*(d1 if l else d0)
                    j1=0. if l else -a[l]*th*wh*d1
                    T[u,0]=si*j0;T[w,0]=co*j0
                    T[u,2]=si*j1;T[w,2]=co*j1
                    T[u,u]+=co;T[w,u]-=si
                    T[u,w]=si*a[l];T[w,w]=co*a[l]
                    G[u,l]=si*b[l];G[w,l]=co*b[l]
                    if all_sources:
                        ic=2 if share else 2+l
                        G[u,ic]=kappa[l]*x[w]
                        G[w,ic]=-kappa[l]*x[u]
                    delta=-a[l]*wh*force
                    path+=delta*xi[i,k,l,j]/b[l]
                    source[u]=si*delta-kappa[l]*x[w]*v[i,k,l]
                    source[w]=co*delta+kappa[l]*x[u]*v[i,k,l]
                _filter(T,G,coef,j,source,mean,C,FC,prior[it],post[it],qq[it],M0[it],M1[it],newmean)
            for r in range(8):
                margins[k,r]=mean[r]
                for l in range(8):limits[k,r,l]=C[r,l]
            logdet,energy=_observe(C,mean,sig[i],inv[k],gain[k],innov[k],L,LI)
            ld+=logdet;target+=energy
        lam.fill(0.);N.fill(0.)
        sensor=thermal=clock=clock_norm=energy=volume=curvature=residual=0.
        for k in range(K-1,-1,-1):
            z,en,res=_observe_reverse(lam,N,inv[k],gain[k],innov[k],sig[i],err[i,k],limits[k],margins[k])
            sensor+=z;energy+=en;residual=max(residual,res)
            for j in range(S-1,-1,-1):
                it=k*S+j
                wh=.5*h if it==0 else h
                u0,u1,u2,u3,u4,u5=_reverse_step(
                    Tstore[it],Gstore[it],prior[it],post[it],qq[it],M0[it],M1[it],
                    lam,N,NG,NF,sm,sm_next,W,m,th,a,b,kappa,wh,saved[it],angles[it],
                    clk[i,k,:,j],v[i,k],xi[i,k,:,j],share,all_sources)
                thermal+=u0;clock+=u1;clock_norm+=u2;energy+=u3
                volume+=u4;curvature+=u5
                _pull(Tstore[it],coef,j,lam,N,NF,sm)
        out[i,0]=thermal+sensor+clock-volume-curvature
        out[i,1]=path;out[i,2]=thermal;out[i,3]=sensor;out[i,4]=clock
        out[i,5]=volume;out[i,6]=curvature
        out[i,7]=energy+(0. if all_sources else clock_norm)
        out[i,8]=clock_norm;out[i,9]=ld
        out[i,10]=abs(target-energy);out[i,11]=residual
    return out

def _speed(data,m,y,tau,mode,shared):
    if mode=="smooth":z=smooth(data,y,tau)
    elif mode=="lagged":z=lagged(data,y,tau)
    elif mode=="center":z=y
    elif mode in ("heat","all"):return np.zeros(y.shape,dtype=np.float64)
    else:raise ValueError("mode must be heat/smooth/lagged/center/all")
    return np.ascontiguousarray(velocity(z,data,m,shared=shared)*np.sqrt(tau/(S*y.shape[1])))


def diagnostics(data,m,theta,tau=TAU,mode="smooth",shared=None,scale=1.):
    """Return y and scores plus diagnostics. Clock scale applies only to
    prescribed directions. 'all' is the joint minimum energy over independent
    clock, heat and sensor coordinates. Use the true shared mask on custom data.
    """
    if m not in (1,2,3) or tau<=0. or len(data)!=10:raise ValueError("invalid model")
    n,K=data[7].shape[:2]
    t=np.broadcast_to(np.asarray(theta,dtype=float),(n,)).copy()
    if (n<1 or K<1 or np.min(data[2])<=0. or np.min(data[3])<=0. or
        np.min(data[6])<=0. or not np.isfinite(t).all()):raise ValueError("invalid data or theta")
    if shared is None:shared=mask(data)
    shared=np.asarray(shared,dtype=np.bool_)
    if shared.shape!=(n,) or np.any(shared & ~mask(data)):
        raise ValueError("invalid shared clock mask")
    y=physical(data,m,tau=tau,theta=t)[0]
    v=_speed(data,m,y,tau,mode,shared)
    if mode in ("heat","all") and scale!=1.:raise ValueError("scale only applies to prescribed controls")
    if scale!=1.:v*=float(scale)
    ans=_kernel(*data,m,tau,t,shared,v,mode=="all",quadrature(m))
    if not np.isfinite(ans).all():raise ArithmeticError("nonfinite tangent label")
    return y,dict(zip(COLUMNS,ans.T))


def generate(data,m,theta,tau=TAU,mode="smooth",shared=None,scale=1.):
    y,scores=diagnostics(data,m,theta,tau,mode,shared,scale)
    return y,scores["score"]


def batch(n,K,m,seed,theta,tau=TAU,mode="smooth",clock="mix",scale=1.):
    return generate(draws(n,K,m,seed,tau=tau,clock=clock),m,theta,tau,mode,scale=scale)
