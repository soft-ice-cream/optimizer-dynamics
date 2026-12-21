"""Tangent baseline, allowing a known shift of the latent initial condition.
The kernel is derived from period_tangent_bound._kernel. Its sole changes are
an additional initial derivative input and initialization of the tangent mean.
"""
from origin import *
from period_tangent_bound import _reverse_step,_filter,_observe,_observe_reverse,_pull
import period_bounded as bounded
@njit
def _kernel(q,p,temp,gamma,det,nu,sig,xi,clk,err,m,tau,theta,shared,v,all_sources,coef,initial):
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
        for l in range(2):
            mean[2*l]=-sqrt(2.)*initial[i,l].real
            mean[2*l+1]=sqrt(2.)*initial[i,l].imag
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


def labels(data,m,t,tau=TAU,kind='free',scale=1.):
    t=np.broadcast_to(t,(len(data[0]),)).copy().astype(float)
    y=bounded.simulate(data,m,t,tau)[0]
    f=fields(data,m,tau,kind,scale)
    speed=np.zeros_like(y.real)
    z=_kernel(*data,m,tau,t,mask(data),speed,True,quadrature(m),f['v'])
    if not np.isfinite(z).all():raise ArithmeticError('Bad minimum energy label')
    return y,z[:,0]-f['div']
