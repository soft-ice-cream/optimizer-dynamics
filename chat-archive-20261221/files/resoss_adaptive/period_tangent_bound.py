"""Exact first-order tangent score for period_bounded.simulate.

API identical to period_tangent. 'smooth' retains the original polynomial
resonant velocity. 'resonant' uses the bounded-force discrete carrier average
when any smoothed carrier amplitude exceeds the saturation radius.
"""
from math import exp,sqrt,sin,cos,pi
import numpy as np
from numba import njit
from period_core import S,TAU,quadrature,draws
from period_shift import mask,smooth
from period_bounded import simulate,derivatives,RADIUS
from period_tangent import COLUMNS,_speed,_filter,_observe,_observe_reverse,_pull


@njit
def _discrete(z,m,F,gamma,nu,shared,h):
    n,K=z.shape[:2]
    res=np.empty((n,K,2))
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
                a=sqrt(h)*(num[0]+num[1])/(1.+den[0]+den[1])
                res[i,k,0]=a;res[i,k,1]=a
            else:
                for l in range(2):res[i,k,l]=sqrt(h)*num[l]/(1.+den[l])
    return res


def resonant_speed(data,m,y,tau=TAU,shared=None):
    """Positive standard-normal clock direction per microstep, [n,K,2]."""
    if shared is None:shared=mask(data)
    return _discrete(smooth(data,y,tau),m,data[2],data[3],data[5],
                     np.asarray(shared,dtype=np.bool_),tau/(S*y.shape[1]))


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
    f0,f1,p00,p02,p22,p000,p002,p022,p222=derivatives(step_state[0],step_state[1],m)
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
            j1=p02+theta*(p002*sm[0]+p022*sm[2])
            lap=p000*v00+2.*p002*v02+p022*v22
        else:
            j0=p02+theta*(p002*sm[0]+p022*sm[2])
            j1=p22+theta*(p022*sm[0]+p222*sm[2])
            lap=p002*v00+2.*p022*v02+p222*v22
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
                f0,f1,d0,d1,d2,_,_,_,_=derivatives(x[0],x[2],m)
                for l in range(2):
                    u=2*l;w=u+1
                    force=f1 if l else f0
                    t=omega[l]+kappa[l]*clk[i,k,l,j]
                    co=cos(t);si=sin(t)
                    angles[it,u]=co;angles[it,w]=si
                    uu=xi[i,k,l,j]+th*(-wh*a[l]/b[l])*force
                    pp=a[l]*x[w]+b[l]*uu
                    x[u],x[w]=co*x[u]+si*pp,co*pp-si*x[u]
                    saved[it,2+u]=x[u];saved[it,2+w]=x[w]
                    if not np.isfinite(x[u]):raise ArithmeticError("nonfinite physical trajectory")
                    j0=-a[l]*th*wh*(d1 if l else d0)
                    j1=-a[l]*th*wh*(d2 if l else d1)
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
    y=simulate(data,m,t,tau=tau)[0]
    v=(resonant_speed(data,m,y,tau,shared) if mode=="resonant" else
       _speed(data,m,y,tau,mode,shared))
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
