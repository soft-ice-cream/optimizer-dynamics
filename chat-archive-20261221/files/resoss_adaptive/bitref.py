"""Single-node, dynamic-probit reference for one-bit oscillator graphs.

Input contains observed signs only. No trained parameters, latent simulator
states, graphs, edge labels, graph size, coupling strength or Torch at inference.
"""
import numpy as np
from numba import njit
from math import cos,sin,sqrt,exp,atan2,erfc,hypot,pi,log

_K=192
_T=12
_D=24
_S=32
_P=16
_RH=.1375*.465
_GAM=.1375
_DV=1.3**2/3.
_SV=(.5**2+.5*1.75+1.75**2)/3.
_INVROOT=1./sqrt(2.*pi)
_C=np.cos(2.*pi*np.arange(_S)/_S)
_SIN=np.sin(2.*pi*np.arange(_S)/_S)
_Z,_W=np.polynomial.hermite_e.hermegauss(5)
_W=_W/np.sum(_W)
_U,_V=np.polynomial.hermite_e.hermegauss(3)
_V=_V/np.sum(_V)
_VX,_VW=np.polynomial.legendre.leggauss(4)
_VX=(1.125+.625*_VX)**2
_VW=.5*_VW
_Z0,_W0=np.polynomial.legendre.leggauss(48)
_W0=_W0/2.
_R0=np.sqrt(1.15+.7*_Z0)
_RINIT=float(_W0@_R0)
_RINV=float(_W0@(1./_R0))
_RATIO=np.log(np.sqrt(2.)*_R0[:,None]/(4.*(.089+.071*_Z0[None,:])))
_G0=float(_W0@_RATIO@_W0)
_GV=float(_W0@((_RATIO-_G0)**2)@_W0)

@njit(inline='always')
def _clip(x,lo,hi):
    return max(lo,min(hi,x))

@njit(inline='always')
def _pr(z):
    return .5*erfc(-z/sqrt(2.))

@njit(inline='always')
def _mills(z):
    if z< -14.:
        v=-1./z
        return -z+v*(1.-2.*v**2+10.*v**4-74.*v**6)
    return _INVROOT*exp(-.5*z*z)/_pr(z)

@njit
def _start(y,state):
    p=np.empty(_T)
    d=0.
    prev=0.
    for t in range(_T):
        a=0.;b=0.
        for i in range(_P):
            a+=_C[2*i]*y[t*_P+i]
            b-=_SIN[2*i]*y[t*_P+i]
        if a*a+b*b<1.e-14:
            p[t]=prev
        else:
            phi=atan2(b,a)
            if t:
                phi=prev+atan2(sin(phi-prev),cos(phi-prev))
            p[t]=phi
        if t:d+=(p[t]-prev)**2
        prev=p[t]
    for j in range(_K):
        u=_clip((j-7.5)/16.,0.,11.)
        left=min(10,int(u))
        state[j,0]=_G0
        state[j,1]=(left+1-u)*p[left]+(u-left)*p[left+1]
    return d/11.

@njit
def _radial(g0,var,cond):
    if not cond:return _RINIT,_RINV
    # Conditional on g0=log(sqrt(2)*R0/(4*sigma)), the prior density
    # of R0 is proportional to R0^2 between two truncated endpoints.
    m=0.;f=0.
    for j in range(len(_Z)):
        r=sqrt(8.)*exp(_clip(g0+_Z[j]*sqrt(_clip(var,0.,1.)),-1.,4.))
        lo=_clip(.018*r,sqrt(.45),sqrt(1.85))
        hi=_clip(.16*r,sqrt(.45),sqrt(1.85))
        den=lo*lo+lo*hi+hi*hi
        m+=_W[j]*(.75*(hi+lo)*(hi*hi+lo*lo)/den)
        f+=_W[j]*(1.5*(hi+lo)/den)
    return m,f

@njit
def _sites(y,x,old,cov,mode,damp,nodes,weights):
    # Twice differentiable Gaussian factors in log-ratio and unwrapped phase.
    for k in range(_K):
        g=x[k,0];p=x[k,1]
        angle=2.*pi*(k%16)/16.+p
        a=old[k,0];b=old[k,1];c=old[k,2]
        d=old[k,3];e=old[k,4]
        cavity=False
        if mode:
            va=cov[k,0];vb=cov[k,1];vc=cov[k,2]
            det=va*vc-vb*vb
            if det>1.e-16:
                A=vc/det-a;B=-vb/det-b;C=va/det-c
                den=A*C-B*B
                if A>0. and C>0. and den>1.e-12:
                    sa=C/den;sb=-B/den;sc=A/den
                    u=a*g+b*p-d;v=b*g+c*p-e
                    gc=g+sa*u+sb*v;pc=p+sb*u+sc*v
                    cavity=0.<sa<4. and 0.<sc<2.
        if cavity:
            # Integrate over the cavity log-ratio. Conditional on it, the
            # phase is Gaussian. Moment-match its noisy cosine before
            # the scalar truncation, retaining the phase-cosine covariance.
            sd=sqrt(sa)
            slope=sb/sd
            var=max(1.e-14,sc-slope*slope)
            zeta=exp(-var)
            base=pc+2.*pi*(k%16)/16.
            total=0.;mg=0.;mp=0.;gg=0.;gp=0.;pp=0.
            for j in range(len(nodes)):
                dx=sd*nodes[j];dy=slope*nodes[j]
                mag=y[k]*exp(_clip(gc+dx,-3.,4.5))
                co=cos(base+dy);si=sin(base+dy)
                mean=mag*sqrt(zeta)*co
                sv=.5*(1.-zeta)*(1.-zeta*(co*co-si*si))
                sdw=sqrt(1.+mag*mag*max(0.,sv))
                z=mean/sdw
                bias=-mag*var*sqrt(zeta)*si/sdw
                w=weights[j]*_pr(z)
                h=weights[j]*_INVROOT*exp(-.5*z*z)*bias
                total+=w;mg+=dx*w;mp+=dy*w+h
                gg+=dx*dx*w;gp+=dx*(dy*w+h)
                pp+=(dy*dy+var)*w+(2.*dy-bias*z)*h
            if total>1.e-12:
                mg/=total;mp/=total
                aa=gg/total-mg*mg;bb=gp/total-mg*mp;cc=pp/total-mp*mp
                q=aa*cc-bb*bb
                if aa>0. and cc>0. and q>1.e-16:
                    a1=cc/q-A;b1=-bb/q-B;c1=aa/q-C
                    # A nonlinear probit factor may have negative curvature
                    # along scale. Project it to PSD and preserve its mean.
                    mid=.5*(a1+c1);dif=.5*(a1-c1)
                    eig=hypot(dif,b1)
                    if mid<eig:
                        if mid+eig<=0.:
                            a1=0.;b1=0.;c1=0.
                        else:
                            h=.5*(mid+eig)
                            a1=h*(1.+dif/eig);c1=h*(1.-dif/eig);b1=h*b1/eig
                    d1=a1*(gc+mg)+b1*(pc+mp)+A*mg+B*mp
                    e1=b1*(gc+mg)+c1*(pc+mp)+B*mg+C*mp
                else:cavity=False
            else:cavity=False
        if not cavity:
            # Initial probit Fisher scoring step, also used as a fallback.
            mag=y[k]*exp(_clip(g,-2.,3.8))
            f=mag*cos(angle);df=-mag*sin(angle)
            q=_mills(f);w=max(0.,q*(q+f))
            a1=w*f*f;b1=w*f*df;c1=w*df*df
            d1=a1*g+b1*p+q*f
            e1=b1*g+c1*p+q*df
        old[k,0]=a+damp*(a1-a)
        old[k,1]=b+damp*(b1-b)
        old[k,2]=c+damp*(c1-c)
        old[k,3]=d+damp*(d1-d)
        old[k,4]=e+damp*(e1-e)

@njit
def _transition(x,h,speed,inv,drift,force,micro):
    rate=exp(-2.*_GAM*h)
    for k in range(_K):
        u=x[k,1]
        dx=.5*(x[min(k+1,_K-1),1]-u)
        ir=inv*exp(_clip(x[0,0]-x[k,0],-.7,1.))
        bath=2.*h*_RH*ir*ir
        v1=0.;v2=0.;q1=0.;q2=0.;q3=2.*h*speed
        f11=0.;f12=0.;f21=0.;f22=0.
        for s in range(2):
            j=(2*k+s)%_S
            p=u+s*dx
            cp=cos(p);sp=sin(p)
            ct=_C[j];st=_SIN[j]
            c=cp*ct-sp*st;t=sp*ct+cp*st
            if micro:
                q1+=bath*t*t;q2+=bath*t*c;q3+=bath*c*c
                v1+=-2.*_GAM*h*t*t+.5*bath*(c*c-t*t)
                v2+=-(2.*_GAM*h+bath)*t*c
                b=h*ir*rate*(.5 if k==0 and s==0 else 1.)
                f11+=b*t*ct;f12-=b*t*st
                f21+=b*c*ct;f22-=b*c*st
            else:
                q1+=.5*bath;q3+=.5*bath
                v1-=_GAM*h
                b=.5*h*ir
                f11+=b*sp;f12-=b*cp
                f21+=b*cp;f22+=b*sp
        drift[k,0]=v1;drift[k,1]=v2
        drift[k,2]=q1;drift[k,3]=q2;drift[k,4]=q3
        force[k,0]=f11;force[k,1]=f12
        force[k,2]=f21;force[k,3]=f22

@njit
def _smooth(sites,init,dt,drift,x,cov,adj,ops,prec):
    pred=np.empty((_K+1,3))
    P=np.empty((_K+1,3,3))
    pred[0,0]=_G0;pred[0,1]=init;pred[0,2]=0.
    P[0].fill(0.);P[0,0,0]=_GV;P[0,1,1]=20.;P[0,2,2]=_DV
    evidence=0.
    for k in range(_K):
        a=sites[k,0];b=sites[k,1];c=sites[k,2]
        t=sites[k,3]-a*pred[k,0]-b*pred[k,1]
        v=sites[k,4]-b*pred[k,0]-c*pred[k,1]
        p=P[k,0,0];q=P[k,0,1];r=P[k,1,1]
        det=max(0.,a*c-b*b)
        den=1.+a*p+2.*b*q+c*r+det*(p*r-q*q)
        if den<=0.:raise ArithmeticError('Nonpositive innovation determinant')
        d=(a+det*r)/den;e=(b-det*q)/den;f=(c+det*p)/den
        u=((1.+b*q+c*r)*t-(a*q+b*r)*v)/den
        w=((1.+a*p+b*q)*v-(b*p+c*q)*t)/den
        evidence+=.5*((t+sites[k,3])*pred[k,0]+(v+sites[k,4])*pred[k,1]
                       -log(den)+t*(p*u+q*w)+v*(q*u+r*w))
        prec[k,0]=d;prec[k,1]=e;prec[k,2]=f
        adj[k,0]=u;adj[k,1]=w;adj[k,2]=0.
        for i in range(3):
            pred[k+1,i]=pred[k,i]+P[k,i,0]*u+P[k,i,1]*w
            s=P[k,i,0]*d+P[k,i,1]*e
            z=P[k,i,0]*e+P[k,i,1]*f
            ops[k,i,0]=(1. if i==0 else 0.)-s
            ops[k,i,1]=(1. if i==1 else 0.)-z
            ops[k,i,2]=(1. if i==2 else 0.)
            for j in range(i+1):
                term=P[k,i,j]-s*P[k,0,j]-z*P[k,1,j]
                P[k+1,i,j]=term;P[k+1,j,i]=term
        for j in range(3):ops[k,1,j]+=dt*ops[k,2,j]
        pred[k+1,0]+=drift[k,0]
        pred[k+1,1]+=drift[k,1]+dt*pred[k+1,2]
        P[k+1,0,0]+=drift[k,2]
        P[k+1,0,1]+=drift[k,3]+dt*P[k+1,0,2]
        P[k+1,1,0]=P[k+1,0,1]
        P[k+1,1,1]+=drift[k,4]+2.*dt*P[k+1,1,2]+dt*dt*P[k+1,2,2]
        P[k+1,1,2]+=dt*P[k+1,2,2]
        P[k+1,2,1]=P[k+1,1,2]
    adj[_K].fill(0.)
    L=np.zeros((3,3));B=np.empty((3,3))
    for k in range(_K-1,-1,-1):
        for i in range(3):
            for j in range(3):
                adj[k,i]+=ops[k,j,i]*adj[k+1,j]
                B[i,j]=(L[i,0]*ops[k,0,j]+L[i,1]*ops[k,1,j]+L[i,2]*ops[k,2,j])
        for i in range(3):
            for j in range(3):
                L[i,j]=ops[k,0,i]*B[0,j]+ops[k,1,i]*B[1,j]+ops[k,2,i]*B[2,j]
        L[0,0]+=prec[k,0];L[0,1]+=prec[k,1]
        L[1,0]+=prec[k,1];L[1,1]+=prec[k,2]
        for i in range(2):
            v=pred[k,i]
            for j in range(3):
                v+=P[k,i,j]*adj[k,j]
                B[i,j]=P[k,i,0]*L[0,j]+P[k,i,1]*L[1,j]+P[k,i,2]*L[2,j]
            x[k,i]=v
            for j in range(i+1):
                cov[k,i+j]=P[k,i,j]-B[i,0]*P[k,0,j]-B[i,1]*P[k,1,j]-B[i,2]*P[k,2,j]
    return evidence

@njit
def _curvature(ops,force,prec,out):
    A=np.zeros((3,_D))
    for k in range(_K):
        t=2*(k//_P)
        for i in range(t+2):
            a=prec[k,0]*A[0,i]+prec[k,1]*A[1,i]
            b=prec[k,1]*A[0,i]+prec[k,2]*A[1,i]
            for j in range(i+1):
                out[i,j]+=a*A[0,j]+b*A[1,j]
        for i in range(t+2):
            a=A[0,i];b=A[1,i];c=A[2,i]
            for j in range(3):
                A[j,i]=ops[k,j,0]*a+ops[k,j,1]*b+ops[k,j,2]*c
        A[0,t]+=force[k,0];A[0,t+1]+=force[k,1]
        A[1,t]+=force[k,2];A[1,t+1]+=force[k,3]
    for i in range(_D):
        for j in range(i):out[j,i]=out[i,j]

@njit
def _out(x,cov,adj,force,r0,m,u,orientation,micro):
    for t in range(_T):
        a=0.;b=0.;c=0.;d=0.
        for j in range(_P):
            k=t*_P+j
            c+=force[k,0]*adj[k+1,0]+force[k,2]*adj[k+1,1]
            d+=force[k,1]*adj[k+1,0]+force[k,3]*adj[k+1,1]
            for s in range(2):
                r=2*j+s
                nxt=min(k+s,_K-1)
                ph=.5*(x[k,1]+x[nxt,1])
                lr=.5*(x[k,0]+x[nxt,0])-x[0,0]
                amp=r0*exp(_clip(lr,-1.,.7)-.5*max(0.,cov[k,2]))
                cp=cos(ph);sp=sin(ph)
                if micro:
                    z=2.*amp*(cp*_C[r]-sp*_SIN[r])
                    a+=z*_C[r];b-=z*_SIN[r]
                else:
                    a+=amp*cp;b+=amp*sp
        m[t]=orientation*complex(a,b)/_S
        u[t]=orientation*complex(c,d)

@njit
def _batch(y,eps,rounds,ep,micro,conditional,speed_method,damp,gram,nodes,weights):
    n=len(y)
    m=np.empty((n,_T),np.complex128);u=np.empty_like(m)
    G=np.zeros((n if gram else 0,_D,_D))
    h=eps/_S
    x=np.empty((_K,2));cov=np.empty((_K,3))
    ops=np.empty((_K,3,3));prec=np.empty((_K,3))
    adj=np.empty((_K+1,3));sites=np.empty((_K,5))
    force=np.empty((_K,4));drift=np.empty((_K,5))
    z=np.empty(_K)
    bank_m=np.empty((len(_VX),_T),np.complex128)
    bank_u=np.empty_like(bank_m)
    bank_H=np.empty((len(_VX),_D,_D))
    bank_ll=np.empty(len(_VX))
    for row in range(n):
        orientation=y[row,0]
        for k in range(_K):z[k]=orientation*y[row,k]
        sites.fill(0.);cov.fill(0.)
        d=_start(z,x)
        init=x[0,1]
        speed=_SV
        if speed_method==1 or speed_method==3:
            q=1.5*(d-.045-_DV*eps*eps)/eps-_RH
            speed=_clip(.6*_SV+.4*q,.5**2,1.75**2)
        for step in range(rounds):
            r0,ir=_radial(x[0,0],cov[0,0],conditional and step>0)
            _transition(x,h,speed,ir,drift,force,micro)
            _sites(z,x,sites,cov,ep and step>0,damp if step else 1.,nodes,weights)
            if step==rounds-1 and speed_method>=2:break
            _smooth(sites,init,2.*h,drift,x,cov,adj,ops,prec)
        if speed_method<2:
            _out(x,cov,adj,force,r0,m[row],u[row],orientation,micro)
            if gram:_curvature(ops,force,prec,G[row])
        else:
            # Hold the Gaussian sites fixed and integrate the unknown clock
            # speed with its original prior, using the Kalman normalizer.
            for j in range(len(_VX)):
                for k in range(_K):drift[k,4]+=2.*h*(_VX[j]-speed)
                speed=_VX[j]
                bank_ll[j]=log(_VW[j])+_smooth(sites,init,2.*h,drift,x,cov,adj,ops,prec)
                _out(x,cov,adj,force,r0,bank_m[j],bank_u[j],orientation,micro)
                if gram:
                    bank_H[j].fill(0.)
                    _curvature(ops,force,prec,bank_H[j])
            tw=0.;high=bank_ll.max()
            for j in range(len(_VX)):
                bank_ll[j]=exp(bank_ll[j]-high)
                tw+=bank_ll[j]
            m[row].fill(0.);u[row].fill(0.)
            for j in range(len(_VX)):
                h0=bank_ll[j]/tw
                for k in range(_T):
                    m[row,k]+=h0*bank_m[j,k]
                    u[row,k]+=h0*bank_u[j,k]
                if gram:
                    for a in range(_D):
                        for b in range(_D):G[row,a,b]+=h0*bank_H[j,a,b]
    return m,u,G

def _solve(y,eps,*,rounds=5,ep=True,micro=True,conditional=True,speed_method=2,
           damp=.7,gram=False,points=5):
    y=np.asarray(y)
    if (y.ndim!=3 or y.shape[1:]!=(_T,_P) or np.iscomplexobj(y)
        or not np.all((y==1)|(y==-1))):
        raise ValueError('Expected one-bit signs +/-1 with shape [N,12,16]')
    if not (np.isfinite(eps) and eps>0 and rounds>0 and 0.<damp<=1.):
        raise ValueError('Require positive eps, rounds >= 1 and damping in (0,1]')
    a=np.ascontiguousarray(y,dtype=np.float64).reshape(-1,_K)
    if points not in (3,5):raise ValueError('Require 3 or 5 log-ratio quadrature points')
    grid=(_Z,_W) if points==5 else (_U,_V)
    m,u,G=_batch(a,float(eps),int(rounds),ep,micro,conditional,int(speed_method),float(damp),gram,*grid)
    if not (np.isfinite(m).all() and np.isfinite(u).all() and np.isfinite(G).all()):
        raise ArithmeticError('Unstable probit smoother')
    return m,u,G

def estimate(y,eps):
    """Posterior carrier and forcing-response estimates in node_features units."""
    m,u,_=_solve(y,eps)
    return m,u

def estimate_gram(y,eps):
    """Also return the 24 x 24 local Gaussian surrogate information matrix."""
    return _solve(y,eps,gram=True)

def estimate_fast(y,eps,*,gram=False):
    """A smaller quadrature for large batches. Return H only when requested."""
    m,u,g=_solve(y,eps,rounds=4,points=3,gram=gram)
    return (m,u,g) if gram else (m,u)

def estimate_averaged(y,eps,*,gram=False):
    """Carrier-averaged dynamics while retaining every binary observation."""
    m,u,g=_solve(y,eps,micro=False,gram=gram)
    return (m,u,g) if gram else (m,u)
