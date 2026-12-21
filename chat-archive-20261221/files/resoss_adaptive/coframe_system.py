"""A stroboscopic response-learning experiment for nonlinear internal resonance.

The state z=(q-i*p)/sqrt(2) is read at complete nominal periods. A homogeneous
Markov transition uses a full kick at every substep, including the first.
The coupling potential is bounded exactly as in the earlier partial sensors.
"""
from common import *
from period_core import njit,S
from period_bounded import derivatives
from dataclasses import dataclass,replace
from math import sqrt,sin,cos,pi,exp
from functools import lru_cache
@dataclass(frozen=True)
class Spec:
    m:int=3
    K:int=12
    tau:float=.72
    nu:float=1.
    heat:float=1.
    gamma:tuple=(.12,.16)
    temperature:tuple=(.4,.55)
    detune:float=.4
    def __post_init__(self):
        if self.m not in (1,2,3) or self.K<1 or self.tau<=0. or min(self.nu,self.heat)<0.:
            raise ValueError('Invalid oscillator')
    @property
    def h(self):return self.tau/(self.K*S)
    @property
    def freq(self):return np.array([1.,float(self.m)])
    @property
    def factors(self):
        g=np.exp(-2.*self.h*np.array(self.gamma))
        b=self.heat*np.sqrt(np.array(self.temperature)*(-np.expm1(-4.*self.h*np.array(self.gamma))))
        return g,b
def conditions(n,seed):
    g=np.random.default_rng(seed)
    z=np.sqrt(g.uniform(.45,1.85,(n,2)))*np.exp(1j*g.uniform(-np.pi,np.pi,(n,2)))
    t=g.uniform(-.8,.8,(n,2))
    return z,t
def draws(n,d,seed):
    g=np.random.default_rng(seed)
    return g.normal(size=(n,d.K,2,S)),g.normal(size=(n,d.K,S))
def stack(q):
    return np.stack([q.real,q.imag],axis=-1).reshape(*q.shape[:-1],2*q.shape[-1])
def unstack(q):
    return q[...,::2]+1j*q[...,1::2]
def phasor(r):return np.exp(1j*r)

@njit
def _run(z,theta,xi,clock,m,g,b,h,nu,det,details):
    n,K=xi.shape[:2]
    end=np.empty((n,2),np.complex128)
    impulse=np.zeros((n,K,2),np.complex128)
    base=np.zeros((n,K,2),np.complex128)
    angles=np.empty((n,K))
    peak=np.zeros(n)
    tmp=np.empty(2,np.complex128)
    for i in range(n):
        tmp[0]=z[i,0];tmp[1]=z[i,1]
        phi=0.
        for k in range(K):
            for j in range(S):
                q1=sqrt(2.)*tmp[0].real;q2=sqrt(2.)*tmp[1].real
                D=derivatives(q1,q2,m)
                peak[i]=max(peak[i],abs(q1),abs(q2))
                v=nu*sqrt(h)*clock[i,k,j]
                for l in range(2):
                    freq=1 if l==0 else m
                    omega=2.*pi*freq/S
                    a=omega+freq*v+(h*det if l else 0.)
                    u=tmp[l]
                    noise=-b[l]*xi[i,k,l,j]/sqrt(2.)
                    y=g[l]*(u.imag+h*theta[i,l]*D[l]/sqrt(2.))+noise
                    tmp[l]=complex(cos(a),sin(a))*complex(u.real,y)
                    if details:
                        # The clock increment at j acts after the impulse.
                        p=omega*j
                        beta=p+freq*phi
                        base[i,k,l]+=noise*complex(sin(p),cos(p))
                        impulse[i,k,l]+=noise*complex(sin(beta),cos(beta))
                phi+=v
            angles[i,k]=phi
        for l in range(2):end[i,l]=tmp[l]
    return end,angles,impulse,base,peak

def physical(z,t,e,c,d,details=True):
    n=len(z)
    if z.shape!=(n,2)or t.shape!=z.shape or e.shape!=(n,d.K,2,S)or c.shape!=(n,d.K,S):raise ValueError
    y,v,a,b,peak=_run(z,t,e,c,d.m,*d.factors,d.h,d.nu,d.detune,details)
    if not np.isfinite(y).all():raise ArithmeticError
    return dict(end=y,phi=v,heat=a,static=b,peak=peak)

@njit
def _drift(z,t,m,g1,g2,det,kind):
    """Average of kicks and the Wirtinger derivatives of that average.

    kind 0: no coupling. 1: resonant drift. 2: polynomial forced.
    3: uniform 128-angle integration. 4: 32-angle finite carrier.
    """
    n=len(z)
    v=np.empty((n,2),np.complex128)
    P=np.zeros((n,2,2),np.complex128)
    Q=np.zeros((n,2,2),np.complex128)
    c=2.**(-.5*(m+1))
    freq=(1,m)
    for i in range(n):
        x=z[i,0];y=z[i,1]
        P[i,0,0]=-g1;P[i,1,1]=complex(-g2,det)
        v[i,0]=P[i,0,0]*x;v[i,1]=P[i,1,1]*y
        if kind==0:continue
        if kind==2 or (kind==1 and max(abs(x),abs(y))*sqrt(2.)<=4.):
            v[i,0]+=1j*t[i,0]*c*m*x.conjugate()**(m-1)*y
            v[i,1]+=1j*t[i,1]*c*x**m
            P[i,0,1]+=1j*t[i,0]*c*m*x.conjugate()**(m-1)
            P[i,1,0]+=1j*t[i,1]*c*m*x**(m-1)
            if m>1:Q[i,0,0]+=1j*t[i,0]*c*m*(m-1)*x.conjugate()**(m-2)*y
        else:
            L=S if kind==4 else 128
            for j in range(L):
                a=2.*pi*j/L
                u=complex(cos(a),sin(a));w=complex(cos(m*a),sin(m*a))
                D=derivatives(sqrt(2.)*(u*x).real,sqrt(2.)*(w*y).real,m)
                for l in range(2):
                    f=1j*t[i,l]*(u.conjugate() if l==0 else w.conjugate())/L
                    v[i,l]+=f*D[l]/sqrt(2.)
                    P[i,l,0]+=.5*f*u*D[2+l];Q[i,l,0]+=.5*f*u.conjugate()*D[2+l]
                    P[i,l,1]+=.5*f*w*D[3+l];Q[i,l,1]+=.5*f*w.conjugate()*D[3+l]
    return v,P,Q
def drift(z,t,d,kind=1):
    return _drift(z,t,d.m,*d.gamma,d.detune,kind)
def trajectory(z,t,d,kind=1,local=True,linear=True):
    n=len(z);a=d.tau/d.K
    pos=np.empty((n,d.K+1,2),complex);pos[:,0]=z
    P=np.empty((n,d.K,2,2),complex);Q=np.empty_like(P)
    I=np.eye(2)[None]
    for k in range(d.K):
        x=pos[:,k]if local else z
        v,r,s=drift(x,t,d,kind)
        y=x+(.5*a)*v
        f,p,q=drift(y,t,d,kind)
        pos[:,k+1]=pos[:,k]+a*f
        if linear:
            P[:,k]=I+a*(p+.5*a*(p@r+q@s.conj()))
            Q[:,k]=a*(q+.5*a*(p@s+q@r.conj()))
        else:P[:,k]=I;Q[:,k]=0.
    return pos,P,Q
def independent(z,t,e,c,d):
    q=z.real*np.sqrt(2.);p=-z.imag*np.sqrt(2.)
    g,b=d.factors
    for k in range(d.K):
        for j in range(S):
            f=np.array([derivatives(float(a),float(y),d.m)[:2]for a,y in q])
            pp=g*(p-t*d.h*f)+b*e[:,k,:,j]
            ang=d.freq*(2.*np.pi/S+d.nu*np.sqrt(d.h)*c[:,k,j,None])+d.h*np.array([0.,d.detune])
            q,p=q*np.cos(ang)+pp*np.sin(ang),pp*np.cos(ang)-q*np.sin(ang)
    return (q-1j*p)/np.sqrt(2.)
def check():
    rows=[]
    for m in (1,2,3):
        for K,heat in ((2,.1),(12,1.),(4,0.)):
            n=24;s=3600000000+m*10000+K*100
            d=Spec(m=m,K=K,heat=heat)
            z,t=conditions(n,s);e,c=draws(n,d,s+5)
            y=physical(z,t,e,c,d)
            direct=independent(z,t,e,c,d)
            err=abs(direct-y['end']).max()
            u=np.cumsum(c.reshape(n,-1),axis=1).reshape(c.shape)*d.nu*np.sqrt(d.h)
            phi=u-c*d.nu*np.sqrt(d.h)
            w=np.arange(S)[None,None,:]*(2.*np.pi/S)+phi
            q=-1j*d.factors[1][None,None,:]/np.sqrt(2.)*(phasor(-w[:,:,None,:]*d.freq[None,None,:,None])*e).sum(-1)
            diff=abs(q-y['heat']).max()
            a=drift(z,t,d,1);r=drift(z,t,d,4)
            mean=max(abs(b-k).max()for b,k in zip(a,r))
            g=np.random.default_rng(s+10)
            vec=g.normal(size=z.shape)+1j*g.normal(size=z.shape)
            z[0]*=4.
            h=1.e-6
            val,p,q=drift(z,t,d)
            direct=(drift(z+h*vec,t,d)[0]-drift(z-h*vec,t,d)[0])/(2.*h)
            tan=abs(direct-((p@vec[:,:,None]+q@vec.conj()[:,:,None])[:,:,0])).max()
            v,P,Q=trajectory(z[1:],t[1:],d)
            delta=vec[1:].copy()
            for k in range(K):
                delta=(P[:,k]@delta[:,:,None]+Q[:,k]@delta.conj()[:,:,None])[:,:,0]
            fv=lambda scale:trajectory(z[1:]+scale*vec[1:],t[1:],d)[0][:,-1]
            double=abs(delta-(fv(h)-fv(-h))/(2.*h)).max()
            row=dict(m=m,K=K,heat=heat,physical=err,noise=diff,average=mean,tangent=tan,flow=double)
            rows.append(row);print(row,flush=True)
            assert max(err,diff,mean)<1.e-10 and max(tan,double)<1.e-6
    save('coframe_system_check',rows)
if __name__=='__main__':check()
