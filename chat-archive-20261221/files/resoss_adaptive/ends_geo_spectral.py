"""DCT likelihood with a single *time-common* unobserved detuning.

The endpoint sign is tested by integrating one signed shift per record,
including its cross-term with the coupling direction; detuning is not
independent angular noise in each mode.
"""
from common import np
from math import erf,erfc,sqrt,exp,log,pi,log1p
from scipy.fft import dct
from period_core import njit
from posterior_gate import AMP
from ends_audit_direct import _mass,_logsum,slots,clock_rule
from ends_audit_local import frame
from mixture_limit import spectrum
import ends_geo_quadrature as quad
import ends_geo_model as model

@njit
def _mills(t):
    if t<15.:
        return sqrt(pi/2.)*exp(.5*t*t)*erfc(t/sqrt(2.))
    q=1./(t*t)
    f=1.
    for k in range(8,0,-1):f=1.-(2.*k-1.)*q*f
    return f/t

@njit
def _logint(score,curvature,cut):
    """log E[exp(score*d - curvature*d^2/2)] for d uniform on [-cut,cut]."""
    if cut==0.:return 0.
    a=abs(score)*cut
    b=max(curvature,0.)*cut*cut
    if a+b<.0001:
        return log1p((a*a-b)/6.+(a**4-6.*a*a*b+3.*b*b)/120.
                       +(a**6-15.*a**4*b+45.*a*a*b*b-15.*b**3)/5040.)
    if b<1.e-16:return a+log1p(-exp(-2.*a))-log(2.*a)
    y=sqrt(b);x=a/y
    if x>y:
        return a-.5*b+log(_mills(x-y)-exp(-2.*a)*_mills(x+y))-log(2.*y)
    return .5*x*x+log(sqrt(pi/2.)*(erf((x+y)/sqrt(2.))+erf((y-x)/sqrt(2.))))-log(2.*y)

@njit
def _evidence(z,h,r,trend,w,link,base,bias,slot,m,tau,velocity,mass,cut,boundary):
    n,J=z.shape[:2];K=J+1
    M=slot.shape[2]
    terms=np.empty((len(velocity)*(1+M*M),2));part=np.empty((2,M,2))
    rad=np.empty((2,M,2));thermal=np.empty((2,M,J))
    rr=np.empty(2);v=np.empty(2)
    out=np.empty((n,2))
    for i in range(n):
        for l in range(2):
            rr[l]=min(1.7,max(.2,r[i,l]))
            for p in range(M):
                D,g,s,prior=slot[i,l,p]
                b=-g*rr[l]+.5*D/rr[l]
                mu=r[i,l]-.5*b*tau-.5*bias[i,l]*s/rr[l]
                off=base[i,l];var=s/K+D*tau/3.
                ell=prior;shift=0.
                for j in range(J):
                    u=thermal[l,p,j]=s+D*w[j]
                    x=z[i,j,l].real-b*trend[j];y=h[i,j,l].real
                    shift+=x*y/u
                    ell-=.5*(log(u)+(x*x+y*y)/u)
                    a=D*link[j]
                    mu-=a*x/u;off-=a*y/u;var-=a*a/u
                if not var>0.:raise ArithmeticError('Invalid intercept variance.')
                rad[l,p,0]=ell+shift+(_mass(mu-off,sqrt(var),True)if boundary else 0.)
                rad[l,p,1]=ell-shift+(_mass(mu+off,sqrt(var),True)if boundary else 0.)
        cursor=0
        for t in range(len(velocity)):
            speed=velocity[t]
            v[0]=speed*rr[0]**2
            v[1]=speed*rr[1]**2*m*m
            cross=speed*m*rr[0]*rr[1]
            for l in range(2):
                for p in range(M):
                    ell=shift=score=hit=info=0.
                    for j in range(J):
                        a=thermal[l,p,j]+v[l]*w[j]
                        x=z[i,j,l].imag;u=h[i,j,l].imag
                        ell-=.5*(log(a)+(x*x+u*u)/a)
                        shift+=x*u/a
                        if l==1:
                            d=trend[j]*rr[1]
                            score+=d*x/a;hit+=d*u/a;info+=d*d/a
                    part[l,p,0]=rad[l,p,0]+ell+shift+_logint(score-hit,info,cut)
                    part[l,p,1]=rad[l,p,1]+ell-shift+_logint(score+hit,info,cut)
            for side in range(2):
                terms[cursor,side]=mass[t]+_logsum(part[0,:,side])+_logsum(part[1,:,side])
            cursor+=1
            for p in range(M):
                for q in range(M):
                    ell=mass[t];shift=score=hit=info=0.
                    for j in range(J):
                        a=thermal[0,p,j];b=thermal[1,q,j]
                        x=z[i,j,0].imag;y=z[i,j,1].imag
                        u=h[i,j,0].imag;tgt=h[i,j,1].imag
                        det=a*b+w[j]*(v[0]*b+v[1]*a)
                        A=(b+w[j]*v[1])/det;B=(a+w[j]*v[0])/det;C=-w[j]*cross/det
                        d=trend[j]*rr[1]
                        score+=d*(C*x+B*y)
                        hit+=d*(C*u+B*tgt)
                        info+=B*d*d
                        shift+=x*(A*u+C*tgt)+y*(C*u+B*tgt)
                        ell-=.5*(log(det)+A*(x*x+u*u)+B*(y*y+tgt*tgt)+2.*C*(x*y+u*tgt))
                    terms[cursor,0]=rad[0,p,0]+rad[1,q,0]+ell+shift+_logint(score-hit,info,cut)
                    terms[cursor,1]=rad[0,p,1]+rad[1,q,1]+ell-shift+_logint(score+hit,info,cut)
                    cursor+=1
        for side in range(2):out[i,side]=_logsum(terms[:,side])-log(2.)
    return out

def evidence(y,m,tau,*,amp=AMP,thermal=2,clock=3,sensor=7,cut=1.3,
             adaptive=True,boundary=True,compress=False,radial='fixed',
             carrier=False,shrink=1.,**options):
    if not (np.iscomplexobj(y) and y.ndim==3 and y.shape[2]==2 and y.shape[1]>=2):
        raise ValueError('Invalid complex data.')
    if m not in (1,2,3) or not tau>0. or cut<0. or not np.isfinite(y).all():
        raise ValueError('Bad design or data.')
    z,h,r,trend,w,link,base,bias=frame(y,m,tau,amp,shrink=shrink)
    if compress or radial!='fixed' or carrier:
        pilot=model.chart(y,m,tau,radial=radial,shrink=shrink)
        if radial!='fixed' or carrier:
            if carrier:
                moves=model.geometry(pilot,m,tau,amp=amp)[2]
                path=np.cumsum(moves[:,:,1],axis=1)-moves[:,:,1]+moves[:,:,0]
            else:
                phase=pilot['phase'];r1,r2=np.moveaxis(pilot['r'],2,0)
                psi=phase[:,:,1]-m*phase[:,:,0]
                c=amp*tau/y.shape[1]*2.**(-.5*(m+1))
                step=c*np.stack([-m*r1**(m-1)*r2*np.sin(psi),m*r1**(m-2)*r2*np.cos(psi),
                             r1**m*np.sin(psi),r1**m/r2*np.cos(psi)],axis=-1)
                path=np.cumsum(step,axis=1)-.5*step
            hc=path[:,:,::2]+1j*path[:,:,1::2]*np.clip(r,.2,1.7)[:,None,:]
            base=hc.real.mean(1)
            h=dct(hc,type=2,axis=1,norm='ortho',workers=1)[:,1:]
    if compress:
        slot=quad.candidates(pilot,m,tau,amp=amp,thermal=thermal,sensor=sensor,**options)
    else:
        if options:raise ValueError('Additional slots options require compress=True.')
        slot=slots(z,r,w,m,thermal,sensor,adaptive)
    speed,mass=clock_rule(clock)
    out=_evidence(z,h,r,trend,w,link,base,bias,slot,m,tau,speed,mass,cut,boundary)
    if not np.isfinite(out).all():raise ArithmeticError('Invalid endpoint evidence.')
    return out

def predict(y,m,tau,**kwargs):
    out=evidence(y,m,tau,**kwargs)
    return .5*(out[:,0]-out[:,1])
