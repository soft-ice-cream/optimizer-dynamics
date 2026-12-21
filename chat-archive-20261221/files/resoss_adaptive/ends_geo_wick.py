"""First variation of a posterior response in the short-window DCT model.

Conditional Gaussian sensor moments give a density transport correction.
Initial radial truncation is integrated up to cubic moments. The response
is polynomial in radius and a single harmonic in relative phase.
"""
from common import np
from math import sin,cos,exp,log,sqrt,pi,erfc
from functools import lru_cache
from period_core import njit
from posterior_gate import AMP
from ends_audit_direct import INNER,OUTER,clock_rule,slots
from ends_audit_local import frame
import ends_geo_model as model
import ends_geo_quadrature as quad

@lru_cache(None)
def basis(K):
    j=np.arange(K)
    a=np.cos((np.arange(K)[:,None]+.5)*j*(np.pi/K))*np.sqrt(2./K)
    a[:,0]=1./np.sqrt(K)
    h=np.cumsum(a[::-1],axis=0)[::-1]-.5*a
    return np.stack([a,h,a*a,h*a],axis=-1)

@njit
def _moments(x,s):
    l=(INNER-x)/s;u=(OUTER-x)/s
    if l>=0.:m0=.5*(erfc(l/sqrt(2.))-erfc(u/sqrt(2.)))
    else:m0=.5*(erfc(-u/sqrt(2.))-erfc(-l/sqrt(2.)))
    a=exp(-.5*l*l)/sqrt(2.*pi);b=exp(-.5*u*u)/sqrt(2.*pi)
    m1=a-b
    m2=l*a-u*b+m0
    m3=l*l*a-u*u*b+2.*m1
    m4=l**3*a-u**3*b+3.*m2
    den=x*m0+s*m1
    if den<1.e-200:
        # This candidate carries negligible mass. Use a point approximation
        # inside its support instead of dividing two subnormal tail integrals.
        w=l if l>0. else u
        return log(max(1.e-300,den)),w,w*w,w**3
    return log(den),(x*m1+s*m2)/den,(x*m2+s*m3)/den,(x*m3+s*m4)/den

@njit
def _radial(j,l,m,t,rho,obs,z,h,trend,w,link,base,bias,state,phi,tau,out):
    K=len(obs);eps=tau/K
    D,g,s,prior=state
    force=-g*rho+.5*D/rho
    rice=.5*bias*s/rho
    x=j-.5*tau*force-rice-t*base
    v=s/K+tau*D/3.
    ell=prior
    Q=np.empty((K,3))
    Q[0,0]=0.;Q[0,1]=-1.;Q[0,2]=-1./sqrt(K)
    for a in range(K-1):
        c=s+D*w[a]
        u=z[a].real-force*trend[a]-t*h[a].real
        b=link[a]*D
        x-=b*u/c
        v-=b*b/c
        ell-=.5*(log(c)+u*u/c)
        Q[a+1,0]=u/c
        Q[a+1,1]=s/c-1.
        Q[a+1,2]=b/c
    if v<=0.:raise ArithmeticError('Invalid radial starting variance.')
    sd=sqrt(v)
    mass,z1,z2,z3=_moments(x,sd)
    for k in range(K):
        mean=score=var=cov=intercept=shift=0.
        for a in range(K):
            u=Q[a,0];d=Q[a,1];b=Q[a,2]
            zt=phi[k,a,0];ht=phi[k,a,1]
            mean+=zt*u
            score+=ht*u
            var-=phi[k,a,2]*d
            cov+=phi[k,a,3]*d
            intercept-=zt*b
            shift+=ht*b
        mean=obs[k]-rice-s*mean
        score*=eps
        var*=s
        cov*=eps
        intercept*=s/sd
        shift*=eps/sd
        # Given standardized initial radius w, E[R]=mean+c*w and
        # E[Lambda]=score+d*w with covariance cov-c*d.
        c=intercept;d=shift
        vc=max(0.,var-c*c);gc=cov-c*d
        m1=mean+c*z1
        m2=mean*mean+2.*mean*c*z1+c*c*z2+vc
        m3=mean**3+3.*mean*mean*c*z1+3.*mean*c*c*z2+c**3*z3+3.*m1*vc
        s0=score+d*z1
        s1=score*m1+d*(mean*z1+c*z2)+gc
        s2=score*m2+d*((mean*mean+vc)*z1+2.*mean*c*z2+c*c*z3)+2.*gc*m1
        out[k,0]=s0
        # For the two angular terms only, use a quadratic expansion of
        # rho/r when a literal inverse radius would be singular.
        inv=3.-3.*m1/rho+m2/(rho*rho)
        if l==0:
            if m==1:
                out[k,1]=s0;out[k,2]=inv;out[k,3]=m1
            elif m==2:
                out[k,1]=s1;out[k,2]=rho;out[k,3]=m2
            else:
                out[k,1]=s2;out[k,2]=rho*m1;out[k,3]=m3
        else:
            out[k,1]=m1;out[k,2]=inv;out[k,3]=0.
    return ell+mass

@njit
def _angular(m,t,r1,r2,phase,ref,z,h,trend,w,speed,shared,left,right,
             phi,tau,fac,detvar,R1,R2,Q):
    K=len(phase);eps=tau/K
    s1=left[2];s2=right[2]
    u=-m/r1;v=1./r2
    Q[0,:]=0.
    Q[0,3]=-u;Q[0,4]=-v;Q[0,5]=s1*u*u+s2*v*v
    ell=score=info=0.
    a1=speed*r1*r1;a2=speed*m*m*r2*r2
    cross=speed*m*r1*r2 if shared else 0.
    for j in range(K-1):
        a=s1+w[j]*left[0];b=s2+w[j]*right[0]
        if shared:det=a*b+w[j]*(a1*b+a2*a)
        else:det=(a+w[j]*a1)*(b+w[j]*a2)
        A=(b+w[j]*a2)/det;B=(a+w[j]*a1)/det;C=-w[j]*cross/det
        x=z[j,0].imag-t*h[j,0].imag
        y=z[j,1].imag-t*h[j,1].imag
        p=A*x+C*y;q=C*x+B*y
        ell-=.5*(log(det)+x*p+y*q)
        d=trend[j]*r2
        score+=d*q;info+=d*d*B
        a=A*s1*u+C*s2*v-u
        b=C*s1*u+B*s2*v-v
        Q[j+1,0]=p;Q[j+1,1]=q
        Q[j+1,3]=a;Q[j+1,4]=b
        Q[j+1,5]=-s1*u*a-s2*v*b
        Q[j+1,6]=C*d;Q[j+1,7]=B*d
        Q[j+1,8]=d*(s1*u*C+s2*v*B)
    # One shared Gaussian detuning with the matched prior variance.
    val=detvar/(1.+detvar*info)
    ell+=.5*(val*score*score-log(1.+detvar*info))
    for j in range(K):
        Q[j,0]-=val*score*Q[j,6];Q[j,1]-=val*score*Q[j,7]
        Q[j,2]=s1*u*Q[j,0]+s2*v*Q[j,1]
    change=0.
    for k in range(K):
        a=b=ang=c=d=var=0.
        e=f=g=0.
        for j in range(K):
            zt=phi[k,j,0];ht=phi[k,j,1];z2=phi[k,j,2];zt_ht=phi[k,j,3]
            a+=ht*Q[j,0];b+=ht*Q[j,1]
            ang+=zt*Q[j,2]
            c+=zt_ht*Q[j,3];d+=zt_ht*Q[j,4]
            var+=z2*Q[j,5]
            e+=ht*Q[j,6];f+=ht*Q[j,7];g+=zt*Q[j,8]
        a*=eps;b*=eps
        c=eps*(c-val*e*g);d=eps*(d-val*f*g)
        psi=phase[k]-ang
        var+=val*g*g
        S=sin(psi);C=cos(psi)
        radial=-m*R1[k,1]*R2[k,1]+R1[k,3]*R2[k,0]
        tangent=m*R1[k,2]*R2[k,1]*(a*C-c*S)+R1[k,3]*R2[k,2]*(b*C-d*S)
        change+=fac*exp(-.5*var)*(radial*S+tangent)
        change-=R1[k,0]*ref[k,0]+a*ref[k,1]+R2[k,0]*ref[k,2]+b*ref[k,3]
    return ell,t*change

@njit
def _solve(z,h,r,trend,w,link,base,corr,obs,phase,ref,phi,m,tau,fac,slot,
           speed,mass,detvar):
    n,J=z.shape[:2];K=J+1
    M=slot.shape[2]
    L=np.empty((2,M))
    R=np.empty((2,M,K,4))
    Q=np.empty((K,9));W=np.empty((2*len(speed)*M*M,2))
    out=np.empty((n,2,2))
    for i in range(n):
        r1=min(1.7,max(.2,r[i,0]));r2=min(1.7,max(.2,r[i,1]))
        for side in range(2):
            t=1.-2.*side
            for l in range(2):
                rho=r1 if l==0 else r2
                for j in range(M):
                    L[l,j]=_radial(r[i,l],l,m,t,rho,obs[i,:,2*l],z[i,:,l],h[i,:,l],
                           trend,w,link,base[i,l],corr[i,l],slot[i,l,j],phi,tau,R[l,j])
            cursor=0
            for k in range(len(speed)):
                for shared in range(2):
                    for a in range(M):
                        for b in range(M):
                            ell,d=_angular(m,t,r1,r2,phase[i],ref[i],z[i],h[i],trend,w,
                                speed[k],shared,slot[i,0,a],slot[i,1,b],phi,tau,fac,detvar,R[0,a],R[1,b],Q)
                            W[cursor,0]=ell+L[0,a]+L[1,b]+mass[k]-log(2.)
                            W[cursor,1]=d
                            cursor+=1
            x=np.max(W[:,0]);a=b=0.
            for j in range(len(W)):
                p=exp(W[j,0]-x)
                a+=p;b+=p*W[j,1]
            out[i,side,0]=x+log(a)
            out[i,side,1]=b/a
    return out

def build(y,m,tau,*,amp=AMP,thermal=2,sensor=2,compress=True,prior_order=7,**options):
    p=model.chart(y,m,tau,radial='fixed')
    data=frame(y,m,tau,amp)
    z,h,r,trend,w,link,base,corr=data
    if compress:
        slot=quad.candidates(p,m,tau,amp=amp,thermal=thermal,sensor=sensor,
                             prior_order=prior_order,**options)
    else:
        if options:raise ValueError('Extra options require compress=True.')
        slot=slots(z,r,w,m,thermal,sensor,True)
    a=p['phase']
    psi=a[:,:,1]-m*a[:,:,0]
    obs=p['obs']
    phases=obs[:,:,3]-m*obs[:,:,1]
    fac=amp*2.**(-.5*(m+1))
    rho=np.clip(r,.2,1.7)
    x=rho[:,0,None];t=rho[:,1,None]
    L=fac*m*x**(m-1)*t
    B=fac*x**m
    ref=np.stack([-L*np.sin(psi),L*np.cos(psi),B*np.sin(psi),B*np.cos(psi)],axis=-1)
    return (*data,obs,phases,ref,basis(y.shape[1]),m,tau,fac,slot)

def evidence(y,m,tau,*,clock=3,detvar=1.3**2/3.,**options):
    speed,mass=clock_rule(clock)
    out=_solve(*build(y,m,tau,**options),speed,mass,detvar)
    if not np.isfinite(out).all():raise ArithmeticError('Invalid transported likelihood.')
    return out

def components(y,m,tau,**options):
    out=evidence(y,m,tau,**options)
    return .5*(out[:,0,:]-out[:,1,:])

def predict(y,m,tau,*,strength=1.,**options):
    out=components(y,m,tau,**options)
    return out[:,0]+strength*out[:,1]
