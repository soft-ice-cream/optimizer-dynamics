"""Two-frequency posterior compression in a rotating observation frame.

The exact finite experiment below is the local Gaussian quadrature model.
Its radial drift and annular mass are retained. The physical microstep
experiment remains distinct. All production diagnostics use only Y.
"""
from common import np
from period_core import njit
from math import sqrt,log,exp,tanh
from ends_geo_slots import _logcosh
from ends_audit_direct import _mass,clock_rule,slots
from ends_audit_local import frame
from posterior_gate import AMP

@njit
def _inv(x):
    d=x[0]*x[2]-x[1]*x[1]
    if d<=0.:raise ArithmeticError('Expected a positive-definite angular block.')
    return np.array([x[2]/d,-x[1]/d,x[0]/d])

@njit
def _product(L,M,R):
    a=L[0]*M[0]+L[1]*M[1]
    b=L[0]*M[1]+L[1]*M[2]
    c=L[1]*M[0]+L[2]*M[1]
    d=L[1]*M[1]+L[2]*M[2]
    return np.array([a*R[0]+b*R[1],.5*(a*R[1]+b*R[2]+c*R[0]+d*R[1]),c*R[1]+d*R[2]])

@njit
def _radial(z,h,r,trend,w,link,base,bias,tau,l,s,D,mu):
    """Return even evidence, total odd term, and its drift and boundary terms."""
    n=len(w)+1
    u=r[l]-.5*tau*mu-.5*bias[l]*s/min(1.7,max(.2,r[l]))
    v=s/n+tau*D/3.
    d=base[l];b=ell=g=0.
    for j in range(len(w)):
        a=s+D*w[j]
        x=z[j,l].real-mu*trend[j];y=h[j,l].real
        ell-=.5*(log(a)+(x*x+y*y)/a)
        g+=x*y/a
        b-=mu*trend[j]*y/a
        q=link[j]*D
        u-=q*x/a;d-=q*y/a;v-=q*q/a
    if v<=0.:raise ArithmeticError('Nonpositive radial conditional variance.')
    lp=_mass(u-d,sqrt(v),True);ln=_mass(u+d,sqrt(v),True)
    return ell+.5*(lp+ln),g+.5*(lp-ln),b+.5*(lp-ln)

@njit
def _one(z,h,r,trend,w,link,base,bias,m,tau,state,v,shared,anchor,weight):
    """One conditional candidate, packed P, Q, drift, mass and correction."""
    p=np.empty(14)
    S=np.zeros(3);D=np.zeros(3)
    a=w[0];b=w[anchor]
    L=q=add=0.
    for l in range(2):
        d=state[l,0];s=state[l,2];gamma=state[l,1]
        r0=min(1.7,max(.2,r[l]))
        mu=.5*d/r0-gamma*r0
        u,c,o=_radial(z,h,r,trend,w,link,base,bias,tau,l,s,d,mu)
        L+=u;q+=c;add+=o
        u=1./((s+a*d)*(s+b*d))
        p[l]=u*s;p[l+2]=u*d
        p[12+l]=mu/(s+a*d)
        S[2*l]=s;D[2*l]=d+v*(r0*(m if l else 1.))**2
    if shared:
        D[1]=v*m*min(1.7,max(.2,r[0]))*min(1.7,max(.2,r[1]))
    U=_inv(S+a*D);V=_inv(S+b*D)
    p[4:7]=_product(U,S,V)
    p[7:10]=_product(U,D,V)
    for j in range(len(w)):
        t=w[j];x=z[j,0].imag;y=z[j,1].imag
        u=h[j,0].imag;e=h[j,1].imag
        xx=S[0]+t*D[0];xy=t*D[1];yy=S[2]+t*D[2]
        det=xx*yy-xy*xy
        L-=.5*(log(det)+(yy*(x*x+u*u)+xx*(y*y+e*e)-2.*xy*(x*y+u*e))/det)
        q+=(yy*x*u+xx*y*e-xy*(x*e+y*u))/det
    p[10]=1.;p[11]=add
    if weight and abs(q)>1.e-10:p*=tanh(q)/q
    return p,L+_logcosh(q),q

@njit
def _bank(z,h,r,trend,w,link,base,bias,m,tau,slots,speeds,mass,anchor,weight):
    n=len(z);M=slots.shape[2]
    out=np.zeros((n,14));ref=np.empty(n)
    diagnostics=np.zeros((n,2))
    chosen=np.empty((2,4))
    for i in range(n):
        total=0.;peak=-1.e300;target=0.
        for t in range(speeds.shape[1]):
            for a in range(M):
                chosen[0]=slots[i,0,a]
                for b in range(M):
                    chosen[1]=slots[i,1,b]
                    prior=mass[i,t]+chosen[0,3]+chosen[1,3]
                    for flag in range(2):
                        p,v,L=_one(z[i],h[i],r[i],trend,w,link,base[i],bias[i],m,tau,
                                   chosen,speeds[i,t],flag,anchor,weight)
                        v+=prior
                        if v>peak:
                            factor=exp(peak-v);peak=v
                            out[i]*=factor;total*=factor;target*=factor
                            diagnostics[i]*=factor
                        term=exp(v-peak)
                        out[i]+=term*p
                        target+=term*tanh(L)
                        diagnostics[i,0]+=term*L
                        diagnostics[i,1]+=term*L*L
                        total+=term
        out[i]/=total
        diagnostics[i]/=total
        ref[i]=target/total
    return out,ref,diagnostics

@njit
def _truth(z,h,r,trend,w,link,base,bias,m,tau,slots,speeds,shared,anchor,weight):
    n=len(z);out=np.empty((n,14));ref=np.empty(n)
    for i in range(n):
        p,v,L=_one(z[i],h[i],r[i],trend,w,link,base[i],bias[i],m,tau,
                   slots[i],speeds[i],shared[i],anchor,weight)
        out[i]=p;ref[i]=tanh(L)
    return out,ref

@njit
def _read(z,h,r,trend,w,link,base,bias,tau,p,anchor,weight):
    """Return posterior signal estimates with exact and projected intercepts."""
    a=w[0];b=w[anchor]
    n=len(z)
    out=np.zeros((n,3))
    for i in range(n):
        q=p[i]
        T=q[10]
        radial=angular=drift=0.
        for l in range(2):
            P=q[l];Q=q[l+2]
            ua=P+b*Q;ub=P+a*Q
            if min(P,Q,ua,ub,T)<=0.:raise ArithmeticError('Bad radial moments.')
            for j in range(len(w)):
                radial+=z[i,j,l].real*h[i,j,l].real*(ua*ub)/(P+w[j]*Q)
            s=P*T/(ua*ub);D=Q*T/(ua*ub);mu=q[12+l]/ua
            drift+=T*_radial(z[i],h[i],r[i],trend,w,link,base[i],bias[i],tau,l,s,D,mu)[2]
        u=q[4:7];v=q[7:10]
        A=u+b*v;B=u+a*v
        L=_inv(A);R=_inv(B)
        S=_product(L,u,R);Dmat=_product(L,v,R)
        for j in range(len(w)):
            x=z[i,j,0].imag;y=z[i,j,1].imag
            U=h[i,j,0].imag;V=h[i,j,1].imag
            xx=S[0]+w[j]*Dmat[0]
            xy=S[1]+w[j]*Dmat[1]
            yy=S[2]+w[j]*Dmat[2]
            angular+=(x*U*yy+y*V*xx-xy*(x*V+y*U))/(xx*yy-xy*xy)
        total=radial+angular
        out[i,0]=total+q[11]
        out[i,1]=total+drift
        out[i,2]=total
        if not weight:
            for j in range(3):out[i,j]=tanh(out[i,j])
    return out

def _check(v):
    if not np.isfinite(v).all():raise ArithmeticError('Invalid weighted moments.')

def candidates(args,m,thermal=2,sensor=7,clock=3):
    z,h,r,trend,w=args[:5]
    slot=slots(z,r,w,m,thermal,sensor,True)
    v,p=clock_rule(clock)
    return (slot,np.broadcast_to(v,(len(z),clock)).copy(),
            np.broadcast_to(p,(len(z),clock)).copy())

def project(args,m,tau,*,fit=None,anchor=2,weight=True,details=False,**options):
    if fit is None:fit=candidates(args,m,**options)
    if len(args[4])<=anchor or anchor<=0:raise ValueError('Bad second frequency.')
    p,ref,aux=_bank(*args,m,tau,*fit,anchor,weight)
    _check(p);_check(ref);_check(aux)
    if details:return p,ref,aux
    return p,ref

def truth(args,m,tau,data,*,anchor=2,weight=True):
    d=data
    D=d[2]*d[3];gamma=d[3];s=d[6]**2
    slots=np.stack([D,gamma,s,np.zeros_like(D)],axis=-1)
    shared=(d[8][:,:,0,:]==d[8][:,:,1,:]).all((1,2))
    v=d[5][:,0]**2
    p,ref=_truth(*args,m,tau,slots,v,shared,anchor,weight)
    _check(p);_check(ref)
    return p,ref

def read(args,tau,p,*,anchor=2,weight=True):
    out=_read(*args,tau,p,anchor,weight)
    _check(out)
    return out

def reference(y,m,tau,*,anchor=2,weight=True,amp=AMP,**options):
    """Pure-Y quadrature and its compressed moment approximation."""
    args=frame(y,m,tau,amp=amp)
    p,ref=project(args,m,tau,anchor=anchor,weight=weight,**options)
    return ref,read(args,tau,p,anchor=anchor,weight=weight)
