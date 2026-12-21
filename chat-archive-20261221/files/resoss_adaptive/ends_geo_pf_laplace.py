"""Observation-only physical Gauss-Newton quadrature.

Differentiate all latent microsteps in a period by reverse accumulation,
keeping the four incoming state coordinates and the unknown detuning.
The linearized conditional Gaussian integral is evaluated by backward
messages. The optional within-period attenuation is a clock-bridge
approximation. No hidden trajectory or training labels enter this solver.
"""
from common import np
from math import exp,log,cos,sin,atan2,sqrt,pi
from scipy.special import logsumexp
from period_core import njit,S,quadrature
from period_bounded import derivatives
from posterior_gate import AMP
from ends_audit_direct import INNER,OUTER,clock_rule
from mixture_limit import legendre
import ends_geo_model as model
import ends_geo_quadrature as quad
from ends_geo_alias import _pair
from ends_geo_bound_recenter import _exact
import ends_geo_bound_tangent as tangent
import ends_geo_bound_flow as flow

@njit
def _block(x,h,m,eps,phase,nphase,rho,sign,first,coef,xi,clk,atten,bridge,thermal,
           Y,J,B):
    """Derivative of 8 outputs w.r.t. x, delta and 2S + (1 or 2)S Gaussian draws."""
    dt=eps/S
    q=np.empty((S+1,2));p=np.empty((S+1,2))
    c=np.empty((S,2));s=np.empty((S,2))
    H=np.empty((S,2,2));D=np.empty((2,2,S))
    g=np.empty(2);b=np.empty(2);nu=np.empty(2)
    for l in range(2):
        q[0,l]=sqrt(2.)*x[2*l]*cos(x[2*l+1])
        p[0,l]=-sqrt(2.)*x[2*l]*sin(x[2*l+1])
        g[l]=exp(-2.*h[2+l]*dt);b[l]=sqrt(h[l]*(1.-g[l]*g[l]))
        nu[l]=sqrt(dt)*h[5]*(1. if l==0 else float(m))
        a=cos(phase[l]);u=sin(phase[l])
        for j in range(S):
            t=j/float(S);w=t*(1.-t)
            loss=exp(-.5*atten*nu[l]**2*S*w*(1.-3.*bridge*w))
            z=coef[l,0,j];v=coef[l,1,j]
            D[l,0,j]=loss*(a*z+u*v)
            D[l,1,j]=loss*(a*v-u*z)/rho[l]
        Y[2*l]=0.;Y[2*l+1]=phase[l]
    for j in range(S):
        f=derivatives(q[j,0],q[j,1],m)
        impulse=-sign*AMP*dt*(.5 if first and j==0 else 1.)
        H[j,0,0]=impulse*f[2];H[j,0,1]=impulse*f[3]
        H[j,1,0]=impulse*f[3];H[j,1,1]=impulse*f[4]
        for l in range(2):
            Y[2*l]+=D[l,0,j]*q[j,l]
            Y[2*l+1]+=D[l,1,j]*q[j,l]
            speed=1. if l==0 else float(m)
            a=2.*pi*speed/S+(h[4]*dt if l==1 else 0.)+nu[l]*clk[l,j]
            c[j,l]=cos(a);s[j,l]=sin(a)
            pm=g[l]*(p[j,l]+impulse*f[l])+b[l]*xi[l,j]
            q[j+1,l]=c[j,l]*q[j,l]+s[j,l]*pm
            p[j+1,l]=c[j,l]*pm-s[j,l]*q[j,l]
    A=np.zeros((8,2));P=np.zeros((8,2))
    for l in range(2):
        u=q[S,l];v=p[S,l]
        r=max(1.e-8,sqrt(.5*(u*u+v*v)))
        angle=atan2(-v,u)-nphase[l]
        k=4+2*l
        Y[k]=r
        Y[k+1]=nphase[l]+atan2(sin(angle),cos(angle))
        # Optional polar Ito drift from the thermal diffusion. It changes
        # the deterministic working model only, not the simulator.
        if thermal!=0.:
            Y[k]+=.5*thermal*h[l]*h[l+2]*eps/max(rho[l],.2)
        A[k,l]=u/(2.*r);P[k,l]=v/(2.*r)
        A[k+1,l]=v/(2.*r*r);P[k+1,l]=-u/(2.*r*r)
    for a in range(8):
        delta=0.
        for j in range(S-1,-1,-1):
            for l in range(2):
                angle=p[j+1,l]*A[a,l]-q[j+1,l]*P[a,l]
                if l==1:delta+=dt*angle
                w=s[j,l]*A[a,l]+c[j,l]*P[a,l]
                z=c[j,l]*A[a,l]-s[j,l]*P[a,l]
                if a//2==l:z+=D[l,a%2,j]
                A[a,l]=z;P[a,l]=g[l]*w
                B[a,0,l,j]=b[l]*w
                B[a,1,l,j]=nu[l]*angle
            if h[6]>.5:
                B[a,1,0,j]+=B[a,1,1,j]
                B[a,1,1,j]=0.
            for l in range(2):
                A[a,l]+=P[a,0]*H[j,0,l]+P[a,1]*H[j,1,l]
        for l in range(2):
            J[a,2*l]=sqrt(2.)*(cos(x[2*l+1])*A[a,l]-sin(x[2*l+1])*P[a,l])
            J[a,2*l+1]=p[0,l]*A[a,l]-q[0,l]*P[a,l]
        J[a,4]=delta

@njit
def _message(Y,J,B,x,xi,clk,delta,obs,h,rho,nmu,nV,nkappa,last,mu,V,kappa,grad):
    # Work in absolute delta. Grad stores S^{-1}[b,A,c], with
    # b - A x - c delta the sensor/future conditional contrast.
    E=np.zeros((8,6));R=np.empty((8,6))
    W=np.zeros((8,8));L=np.zeros((8,8))
    size=4 if last else 8
    for j in range(8):
        if j>=size:
            W[j,j]=1.
            continue
        if j<4:
            y=obs[j]
            sd=h[7+j//2]
            if j%2:sd/=rho[j//2]
            W[j,j]=sd*sd
        else:
            y=nmu[j-4]
            for a in range(4,j+1):
                v=0.
                for l in range(a-3):v+=nV[j-4,l]*nV[a-4,l]
                W[j,a]+=v
        z=y-Y[j]+J[j,4]*delta
        for v in range(4):
            z+=J[j,v]*x[v]
            E[j,v+1]=J[j,v]
        E[j,5]=J[j,4]-(nkappa[j-4] if j>=4 else 0.)
        for v in range(2):
            for t in range(S):
                z+=B[j,0,v,t]*xi[v,t]+B[j,1,v,t]*clk[v,t]
        E[j,0]=z
        for a in range(j+1):
            w=0.
            for src in range(2):
                for v in range(2):
                    for t in range(S):
                        w+=B[j,src,v,t]*B[a,src,v,t]
            W[j,a]+=w
    tangent._chol8(W,L)
    for j in range(6):
        tangent._lower(L,E[:,j],R[:,j])
        tangent._upper(L,R[:,j],grad[:,j])
    C=np.empty((4,4));P=np.empty((4,4))
    v=np.empty(4);t=np.empty(4);v2=np.empty(4)
    for j in range(4):
        for a in range(j+1):
            w=0.
            for k in range(size):w+=R[k,j+1]*R[k,a+1]
            C[j,a]=w
        u=b=0.
        for k in range(size):
            u+=R[k,j+1]*R[k,0]
            b-=R[k,j+1]*R[k,5]
        v[j]=u;v2[j]=b
    flow._chol(C,P)
    flow._solve(P,v,mu);flow._solve(P,v2,kappa)
    for j in range(4):
        for a in range(4):t[a]=1. if j==a else 0.
        flow._solve(P,t,C[:,j])
    flow._chol(C,V)
    z0=z1=z2=0.
    for j in range(size):
        u=R[j,0];b=R[j,5]
        for a in range(4):
            u-=R[j,a+1]*mu[a]
            b+=R[j,a+1]*kappa[a]
        z0-=log(L[j,j])+.5*u*u
        z1+=u*b;z2+=b*b
    for a in range(4):z0+=log(V[a,a])
    return z0,z1,z2

@njit
def _posterior(mu,V,kappa,z0,z1,z2,d,wt):
    v0=V[0,0]
    v1=sqrt(V[2,0]**2+V[2,1]**2+V[2,2]**2)
    rho=V[2,0]/v1
    vals=np.empty(len(d))
    peak=-1.e300
    for i in range(len(d)):
        x=mu[0]+d[i]*kappa[0]
        y=mu[2]+d[i]*kappa[2]
        vals[i]=wt[i]+d[i]*(z1-.5*d[i]*z2)+_pair(x,v0,y,v1,rho)
        peak=max(peak,vals[i])
    a=b=0.
    for i in range(len(d)):
        w=exp(vals[i]-peak)
        a+=w;b+=w*d[i]
    return z0+peak+log(a),b/a

@njit
def _solve(obs,r,phase,slot,vel,mass,d,wt,m,eps,coef,sweeps,atten,bridge,thermal):
    n,K=obs.shape[:2]
    M=slot.shape[2]
    out=np.empty((n,2,M,M,len(vel),2))
    h=np.empty(9);X=np.empty((K,4));xi=np.empty((K,2,S));clk=np.empty_like(xi)
    Y=np.empty(8);J=np.empty((8,5));B=np.empty((K,8,2,2,S))
    grad=np.empty((K,8,6))
    mu=np.empty((K,4));V=np.zeros((K,4,4));kappa=np.empty((K,4))
    pred=np.empty(4);u=np.empty(8)
    for i in range(n):
        for a in range(M):
            for b in range(M):
                for l in range(2):
                    t=a if l==0 else b
                    h[l+2]=slot[i,l,t,1]
                    h[l]=slot[i,l,t,0]/h[l+2]
                    h[7+l]=sqrt(slot[i,l,t,2])
                for g in range(len(vel)):
                    h[5]=sqrt(vel[g])
                    prior=slot[i,0,a,3]+slot[i,1,b,3]+mass[g]-log(2.)
                    for common in range(2):
                        h[6]=float(common)
                        for side in range(2):
                            sign=1.-2.*side
                            h[4]=0.
                            xi[:,:,:]=0.;clk[:,:,:]=0.
                            for k in range(K):
                                for l in range(2):
                                    X[k,2*l]=r[i,k,l];X[k,2*l+1]=phase[i,k,l]
                            for it in range(sweeps):
                                z0=z1=z2=0.
                                for k in range(K-1,-1,-1):
                                    last=k+1==K;kk=k if last else k+1
                                    _block(X[k],h,m,eps,phase[i,k],phase[i,kk],r[i,k],sign,
                                           k==0,coef,xi[k],clk[k],atten,bridge,thermal,Y,J,B[k])
                                    a0,a1,a2=_message(Y,J,B[k],X[k],xi[k],clk[k],h[4],obs[i,k],h,r[i,k],
                                                     mu[kk],V[kk],kappa[kk],last,
                                                     mu[k],V[k],kappa[k],grad[k])
                                    z0+=a0;z1+=a1;z2+=a2
                                e,delta=_posterior(mu[0],V[0],kappa[0],z0,z1,z2,d,wt)
                                if it+1==sweeps:
                                    out[i,side,a,b,g,common]=prior+e
                                    break
                                h[4]=delta
                                for j in range(4):
                                    v=mu[0,j]+delta*kappa[0,j]
                                    if j%2==0:v=min(OUTER,max(INNER,v))
                                    X[0,j]=v
                                for k in range(K):
                                    for j in range(8):
                                        v=grad[k,j,0]-grad[k,j,5]*delta
                                        for l in range(4):v-=grad[k,j,l+1]*X[k,l]
                                        u[j]=v
                                    for l in range(2):
                                        for t in range(S):
                                            v=y=0.
                                            for j in range(8):
                                                v+=B[k,j,0,l,t]*u[j]
                                                y+=B[k,j,1,l,t]*u[j]
                                            xi[k,l,t]=v;clk[k,l,t]=y
                                    if common:
                                        for t in range(S):clk[k,1,t]=clk[k,0,t]
                                    if k+1<K:
                                        _exact(X[k],h,xi[k],clk[k],m,eps,phase[i,k],phase[i,k+1],
                                               r[i,k],sign,k==0,coef,pred,X[k+1])
                                        for l in range(2):
                                            X[k+1,2*l]+=.5*thermal*h[l]*h[l+2]*eps/max(.2,r[i,k,l])
    return out

def evidence(y,m,tau,*,clock=2,detune=9,sweeps=2,atten=1.,bridge=1.,thermal_drift=.5,
             thermal=2,sensor=1,prior_order=7,phase='filter',radial='smooth',**kwargs):
    if sweeps<1:raise ValueError('At least one Gaussian sweep is required.')
    p=model.chart(y,m,tau,phase=phase,radial=radial)
    slot=quad.candidates(p,m,tau,thermal=thermal,sensor=sensor,prior_order=prior_order,**kwargs)
    vel,mass=clock_rule(clock);d,wt=legendre(detune,-1.3,1.3)
    z=_solve(p['obs'],p['r'],p['phase'],slot,vel,mass,d,np.log(wt),m,tau/y.shape[1],
             quadrature(m),sweeps,float(atten),float(bridge),float(thermal_drift))
    if not np.isfinite(z).all():raise ArithmeticError('Invalid physical posterior integral.')
    return z

def predict(y,m,tau,**kwargs):
    z=evidence(y,m,tau,**kwargs)
    a=logsumexp(z,axis=(2,3,4,5))
    return .5*(a[:,0]-a[:,1])
