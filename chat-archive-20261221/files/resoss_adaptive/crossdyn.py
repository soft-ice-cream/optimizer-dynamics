"""Microscopic Duffing/Rayleigh oscillator and exact simulation-score labels.

Two independently accelerated Kalman primitives are reused. All physical force,
velocity, covariance, nuisance integration and direction logic belongs to this
single-mode model. Discrete rotations follow the same sign convention as period_core.
"""
from crossdyn_spec import *
from numba import njit
from math import cos,sin,exp,sqrt,pi
from period_global_shift import _phi,_save,_rotate,_boundary,_pull,_ncol
from period_flow_kernel import _observe

@njit
def _f(x):
    t=1./sqrt(1.+.25*x*x)
    return (x*t)**3,3.*x*x*t**5

@njit
def _simulate(q0,p0,F,gamma,d,nu,sig,xi,c,eta,theta,a0,a1,tau,sd,C,track):
    n,k,s=xi.shape
    tr=np.empty((n if track else 0,k,s,8))
    y=np.empty((n,k),np.complex128)
    peak=np.empty(n)
    h=tau/(k*s)
    for i in range(n):
        g=exp(-2.*gamma[i]*h);b=sqrt(F[i]*(1.-g*g))
        q=q0[i];p=p0[i]
        m=0.
        for l in range(k):
            z=sig[i]*complex(eta[i,l,0],eta[i,l,1])
            for j in range(s):
                m=max(max(m,abs(q)),abs(p))
                z+=complex(C[0,j],C[1,j])*q
                f0,fq=_f(q);f1,fp=_f(p)
                w=-h*g/b
                f=w*(a0*f0+a1*f1)
                u=xi[i,l,j]+theta[i]*f
                t=2.*pi/s+h*sd*d[i]+sqrt(h)*nu[i]*c[i,l,j]
                ct=cos(t);st=sin(t)
                if track:
                    tr[i,l,j,0]=ct;tr[i,l,j,1]=st
                    tr[i,l,j,2]=q;tr[i,l,j,3]=p
                    tr[i,l,j,4]=u;tr[i,l,j,5]=f
                    tr[i,l,j,6]=w*a0*fq;tr[i,l,j,7]=w*a1*fp
                x=g*p+b*u
                q,p=ct*q+st*x,ct*x-st*q
            y[i,l]=z
        peak[i]=m
    return y,tr,peak

def simulate(data,theta,law,tau=TAU,sd=SIGMA_DET,track=False):
    theta=np.broadcast_to(theta,(len(data[0]),)).copy().astype(float)
    n,k,s=data[7].shape
    shapes=[(n,)]*7+[(n,k,S)]*2+[(n,k,2)]
    if n<1 or k<1 or s!=S or tau<=0. or sd<0. or len(data)!=10:
        raise ValueError('Invalid configuration')
    if any(v.shape!=w or not np.isfinite(v).all() for v,w in zip(data,shapes)):
        raise ValueError('Invalid simulator inputs')
    if not np.isfinite(theta).all() or any(np.min(data[j])<=0. for j in (2,3,5,6)):
        raise ValueError('Require positive heat, damping, clock and sensor noise scales')
    out=_simulate(*data,theta,*LAW[law],tau,sd,C,track)
    if any(not np.isfinite(v).all() for v in out):raise ArithmeticError('Non-finite oscillator path')
    return out

def directions(y,data,law,tau=TAU,sd=SIGMA_DET):
    """Return standard-clock speeds for known and latent static detuning.
    At pure Rayleigh drag the returned trial directions are deliberately wrong.
    """
    q,p,F,gam,_,nu,sig=data[:7]
    eps=tau/y.shape[1]
    v=eps*(2.*F*gam+nu**2*(q*q+p*p)/2.)
    rho=np.exp(-np.arccosh(1.+v/(4.*sig*sig)))
    z=y.copy();w=np.ones_like(y.real)
    for j in range(1,y.shape[1]):
        z[:,j]+=rho*z[:,j-1];w[:,j]+=rho*w[:,j-1]
    a=np.zeros(len(y),complex);b=np.zeros(len(y))
    for j in range(y.shape[1]-1,-1,-1):
        z[:,j]+=a;w[:,j]+=b
        a=rho*(a+y[:,j]);b=rho*(b+1.)
    r2=abs(z/w)**2
    # For the negative control, use a stiffness direction as if it were present.
    rate=gain(r2)*(1. if law=='rayleigh' else LAW[law][0])
    mass=r2/((F*gam)[:,None]+nu[:,None]**2*r2)
    delta=sd*eps*np.sum(rate*mass,axis=-1)/(1.+sd**2*eps*mass.sum(-1))
    b_dyn=nu[:,None]*mass*rate
    b_joint=nu[:,None]*mass*(rate-sd*delta[:,None])+(sd*delta/nu)[:,None]
    return np.stack([b_dyn,b_joint],axis=-1)*np.sqrt(eps/S)

@njit
def _fields(q0,p0,g,b,sig,scale,y,C,tr,v,store,up,uh,du,covq,covp):
    """Null-chart filter and adjoint, with both displacement and speed retained."""
    k,s=tr.shape[:2]
    z=np.zeros(14);dz=np.zeros(14);col=np.empty(4)
    z[0]=q0;z[1]=p0
    ell=0.
    for l in range(k):
        for j in range(s):
            c=tr[l,j,0];sn=tr[l,j,1]
            x=store[l,j]
            r=C[0,j];t=C[1,j]
            _save(z,x,0,c,sn,g,r,t)
            # State-to-future covariance for the pre-kick momentum.
            xy=z[5];yp=g*z[6]
            x[8]=c*xy+sn*yp;x[9]=c*yp-sn*xy
            x[10]=z[8]+r*xy;x[11]=z[10]+t*xy
            _phi(z,c,sn,g,r,t,b*b)
            _phi(dz,c,sn,g,r,t,0.)
            _rotate(dz,z,scale*v[l])
        ell+=_observe(z,dz,y[l],sig,up[l])
    z.fill(0.);dz.fill(0.)
    for l in range(k-1,-1,-1):
        _boundary(z,dz,up[l])
        for j in range(s-1,-1,-1):
            c=tr[l,j,0];sn=tr[l,j,1]
            _rotate(dz,z,-scale*v[l])
            uh[l,j]=b*(sn*z[0]+c*z[1])
            du[l,j]=b*(sn*dz[0]+c*dz[1])
            _ncol(z,store[l,j],0,col)
            covq[l,j]=-b*(sn*col[0]+c*col[1])
            _ncol(z,store[l,j],6,col)
            covp[l,j]=-b*(sn*col[0]+c*col[1])
            _pull(z,c,sn,g,C[0,j],C[1,j],True)
            _pull(dz,c,sn,g,C[0,j],C[1,j],True)
    return ell

@njit
def _clock(g,b,scale,C,tr,v,xi,up,uh,du):
    """Transport the full Gaussian-null residual at fixed Y and differentiate tilt."""
    k,s=tr.shape[:2]
    q=p=dq=dp=u0=u1=0.
    for l in range(k):
        r=t=0.
        speed=scale*v[l]
        for j in range(s):
            c=tr[l,j,0];sn=tr[l,j,1]
            r-=C[0,j]*(dq+u0);t-=C[1,j]*(dq+u0)
            x=g*p+b*(tr[l,j,4]-uh[l,j])
            q,p=c*q+sn*x,c*x-sn*q
            dq,dp=c*dq+sn*g*dp+speed*p,c*g*dp-sn*dq-speed*q
            u0,u1=c*u0+sn*g*u1,c*g*u1-sn*u0
        z=up[l,0]
        z[7]=z[4]*r+z[5]*t;z[8]=z[5]*r+z[6]*t
        u0+=z[0]*r+z[1]*t;u1+=z[2]*r+z[3]*t
    u0=u1=0.
    for l in range(k-1,-1,-1):
        z=up[l,0]
        r=z[7]-z[0]*u0-z[2]*u1;t=z[8]-z[1]*u0-z[3]*u1
        for j in range(s-1,-1,-1):
            c=tr[l,j,0];sn=tr[l,j,1]
            y=sn*u0+c*u1
            du[l,j]+=b*y
            u0,u1=c*u0-sn*u1+C[0,j]*r+C[1,j]*t,g*y
    dq=dp=change=0.
    for l in range(k):
        speed=scale*v[l]
        for j in range(s):
            x=tr[l,j]
            change+=xi[l,j]*(x[6]*dq+x[7]*dp)+x[5]*du[l,j]
            c=x[0];sn=x[1]
            y=g*x[3]+b*x[4]
            q=c*x[2]+sn*y;p=c*y-sn*x[2]
            t=g*dp+b*du[l,j]
            dq,dp=c*dq+sn*t+speed*p,c*t-sn*dq-speed*q
    return change

@njit
def _heat(g,b,C,tr,xi,up,uh,covq,covp,w):
    """Physical thermal projection, including divergence of a velocity-dependent force."""
    k,s=tr.shape[:2]
    v0=v1=proj=raw=center=0.
    for l in range(k-1,-1,-1):
        for j in range(s-1,-1,-1):
            x=tr[l,j];c=x[0];sn=x[1]
            u=x[4];d=x[5];a=x[6];e=x[7];t=xi[l,j]
            raw+=d*t
            center+=(uh[l,j]-u)*d+covq[l,j]*a+covp[l,j]*e
            f=sn*v0+c*v1
            z=d+b*f
            w[l,j]=z
            proj+=d*z
            v0,v1=c*v0-sn*v1+t*a,g*f+t*e
    a0=a1=b0=b1=0.
    for l in range(k):
        r=t=u=v=0.
        for j in range(s):
            c=tr[l,j,0];sn=tr[l,j,1]
            r+=C[0,j]*a0;t+=C[1,j]*a0
            u+=C[0,j]*b0;v+=C[1,j]*b0
            f=g*a1+b*tr[l,j,5];z=g*b1+b*w[l,j]
            a0,a1=c*a0+sn*f,c*f-sn*a0
            b0,b1=c*b0+sn*z,c*z-sn*b0
        z0=up[l,0]
        proj-=u*(z0[4]*r+z0[5]*t)+v*(z0[5]*r+z0[6]*t)
        a0-=z0[0]*r+z0[1]*t;a1-=z0[2]*r+z0[3]*t
        b0-=z0[0]*u+z0[1]*v;b1-=z0[2]*u+z0[3]*v
    return raw,center,proj

@njit
def _all(q0,p0,F,gamma,d,nu,sig,xi,clock,theta,tau,sd,C,y,tr,dirs):
    n,k,s=tr.shape[:3]
    out=np.empty((n,13))
    store=np.empty((k,s,12));up=np.empty((k,2,9))
    uh=np.empty((k,s));du=np.empty((k,s))
    covq=np.empty((k,s));covp=np.empty((k,s));w=np.empty((k,s))
    h=tau/(k*s)
    for i in range(n):
        g=exp(-2.*gamma[i]*h);b=sqrt(F[i]*(1.-g*g))
        scale=sqrt(h)*nu[i]
        alpha=sd*sqrt(h)/nu[i]
        for mode in range(2):
            v=dirs[i,:,mode]
            ell=_fields(q0[i],p0[i],g,b,sig[i],scale,y[i],C,tr[i],v,store,up,uh,du,covq,covp)
            if mode==0:
                raw,center,proj=_heat(g,b,C,tr[i],xi[i],up,uh,covq,covp,w)
                out[i,0]=raw;out[i,1]=raw+center+theta[i]*proj;out[i,2]=center;out[i,3]=proj
            change=_clock(g,b,scale,C,tr[i],v,xi[i],up,uh,du)
            cv=cs=vs=0.
            for l in range(k):
                for j in range(s):
                    c=clock[i,l,j]
                    cv+=c*v[l];cs+=c;vs+=v[l]
            diff=alpha*(d[i]-alpha*cs)/(1.+k*s*alpha*alpha)*vs
            out[i,4+4*mode]=cv;out[i,5+4*mode]=diff
            out[i,6+4*mode]=ell;out[i,7+4*mode]=change
            if mode==0:out[i,12]=alpha*alpha*vs*vs/(1.+k*s*alpha*alpha)
    return out

COLS=('path','force','center','project','cv','rb','ell','change',
      'cv_joint','rb_joint','ell_joint','change_joint','rb_gain')
def labels(data,theta,law,tau=TAU,sd=SIGMA_DET,debug=False):
    t=np.broadcast_to(theta,(len(data[0]),)).copy().astype(float)
    y,tr,peak=simulate(data,t,law,tau,sd,True)
    dirs=directions(y,data,law,tau,sd)
    values=_all(*data[:9],t,tau,sd,C,y,tr,dirs)
    if not np.isfinite(values).all():raise ArithmeticError('Non-finite supervision')
    d=dict(zip(COLS,values.T))
    force=d['force']
    dyn=force+d['cv']-d['ell']-t*d['change']
    rb=dyn+d['rb']
    joint=force+d['cv_joint']+d['rb_joint']-d['ell_joint']-t*d['change_joint']
    # For pure Rayleigh drag the averaged drift and the clock are orthogonal.
    # Report the zero direction exactly and test a forced stiffness direction.
    out=dict(path=d['path'],force=force,trial=dyn,trial_rb=rb,trial_joint=joint,
             dynamic=force if law=='rayleigh' else dyn,
             reduced=force if law=='rayleigh' else rb,
             joint=force if law=='rayleigh' else joint)
    if debug:return y,out,peak,d,dirs,tr
    return y,out,peak

def polynomials_at_fixed_noise(data,t,law,tau=TAU,sd=SIGMA_DET):
    """Rebuild the score polynomials holding the null chart (u,c,eta) fixed."""
    y,ell,peak,d,dirs,tr=labels(data,t,law,tau,sd,debug=True)
    u=tr[...,4].copy();f=tr[...,5].copy()
    H=np.sum(u*f,axis=(1,2));D=np.sum(f*f,axis=(1,2))
    def at(x):
        xi=u-x*f
        m=_all(*data[:7],xi,data[8],np.full(len(y),x),tau,sd,C,y,tr,dirs)
        v=dict(zip(COLS,m.T))
        force=v['force']
        dyn=force+v['cv']-v['ell']-x*v['change']
        rb=dyn+v['rb']
        joint=force+v['cv_joint']+v['rb_joint']-v['ell_joint']-x*v['change_joint']
        return dict(path=v['path'],force=force,trial_joint=joint,
                    dynamic=force if law=='rayleigh' else dyn,
                    reduced=force if law=='rayleigh' else rb,
                    joint=force if law=='rayleigh' else joint)
    value=[at(z) for z in (-1.,0.,1.)]
    poly=dict(chart=np.column_stack([H,D]))
    for name in value[0]:
        lo,mid,hi=[z[name] for z in value]
        B=.5*(hi-lo);G=.5*(hi+lo)-mid
        poly['coef_'+name]=np.column_stack([mid,B,G])
        if np.max(abs(mid+t*(B+t*G)-ell[name]))>1.e-8:
            raise ArithmeticError('Invalid reconstruction in the fixed null chart')
    if np.max(abs(poly['coef_path']-np.column_stack([H,-D,0.*D])))>1.e-8:
        raise ArithmeticError('Incorrect complete-data likelihood')
    return y,ell,peak,poly
