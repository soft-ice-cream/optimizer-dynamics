"""Condition fine clock increments on observed frame differences and propagate
couplings in the physical microstep model. No hidden simulator values are used."""
from graphchallenge_response import *
from math import cos,sin,pi,exp,sqrt
S=32
def posterior_parameters(y,cal,gen,sample=True):
    n,N,K=y.shape[:3]
    if N>2:
        seq=y.reshape(-1,1,K,P)
        # Supply one dummy neighbor only to evaluate the intercept at a=0.
        F=factors(np.repeat(seq,2,axis=1),cal)[:,:1]
    else:F=factors(y,cal)
    w=softmax(F[...,0,0],axis=-1).reshape(n*N,2,-1)
    if sample:
        j=np.sum(gen.uniform(size=(len(w),2,1))>np.cumsum(w,axis=-1),axis=-1)
        j=np.minimum(j,w.shape[-1]-1)
        D=cal['r_grid'][j[:,0]]
        V=cal['a_grid'][j[:,1]]
    else:
        D=w[:,0]@cal['r_grid']
        V=w[:,1]@cal['a_grid']
    G=cal['gamma']*(1.+.5*(D/cal['heat']-1.))
    return D,V,G
def conditional_increments(delta,r,noise,D,V,trend,gen,*,sample=True):
    """Return the exact conditional normal draw in the linearized angle model.
    Both half-open interval mean phase and the fine increments are defined by
    an underlying continuous Brownian path. The substep integral bridge term
    cannot be removed when simulating the measurement residual.
    """
    m,H=delta.shape;K=H+1
    u=(np.arange(S)+.5)/S
    base=np.sqrt(D[:,None])/r
    speed=V[:,None]
    diag=(speed+base**2)*(2./3.)+noise[:,:-1]**2+noise[:,1:]**2
    sub=(speed+base[:,:-1]*base[:,1:])/6.-noise[:,1:-1]**2
    if sample:
        step=gen.normal(size=(m,K,S))*np.sqrt(speed[:,:,None]/S)
        # Unit interval average after conditioning on its S equally spaced increments.
        half=(step@(1.-u))+np.sqrt(speed/(12.*S*S))*gen.normal(size=(m,K))
        drift=np.sqrt(trend)*gen.normal(size=(m,1))
        predicted=step[:,:-1].sum(2)+np.diff(half,axis=1)+drift
        predicted+=rc.moving(gen,delta.shape)*base+np.diff(gen.normal(size=noise.shape)*noise,axis=-1)
        angle=step+drift[:,:,None]/S
    else:
        predicted=np.zeros_like(delta)
        angle=np.zeros((m,K,S))
    rhs=np.stack([delta-predicted,np.ones_like(delta)],axis=-1)
    h=rc.solve(diag,sub,rhs)
    mu=trend*h[:,:,0].sum(1,keepdims=True)/(1.+trend*h[:,:,1].sum(1,keepdims=True))
    a=h[:,:,0]-mu*h[:,:,1]
    angle+=mu[:,:,None]/S
    angle[:,:-1]+=(speed*a)[:,:,None]*u/S
    angle[:,1:]+=(speed*a)[:,:,None]*(1.-u)/S
    return angle
def draw(y,cal,seed,*,sample=True):
    n,N,K=y.shape[:3]
    g=observations_geom(y)
    gen=np.random.default_rng(seed)
    D,V,G=posterior_parameters(y,cal,gen,sample=sample)
    delta=g['da'].reshape(n*N,K-1)
    r=g['r'].reshape(n*N,K-1)
    sigma=np.sqrt(g['noise']).reshape(-1)
    noise=sigma[:,None]/g['radius'].reshape(n*N,K)
    a=conditional_increments(delta,r,noise,D,V,cal['dtune'],gen,sample=sample)
    return dict(a=a.reshape(n,N,K*S),sigma=sigma.reshape(n,N),D=D.reshape(n,N),G=G.reshape(n,N))
@njit
def _conditional(y,a,D,G,sigma,v0,random,simulate):
    # Prior Gaussian approximation for each singleton. Exact posterior mean
    # under that approximation. If requested, add a conditional residual by
    # the simulation smoother identity.
    n,N,H=y.shape;L=H*2
    out=np.empty_like(a)
    work=np.empty((L,11))
    for b in range(n):
        for i in range(N):
            decay=exp(-2.*G[b,i]/S)
            var=(D[b,i]/G[b,i])*(1.-decay*decay)
            sig=sqrt(P)*sigma[b,i]
            x=0.;p=0.;xx=v0;xp=0.;pp=v0
            tmpx=0.;tmpp=0.
            if simulate:
                tmpx=sqrt(v0)*random[b,i,0];tmpp=sqrt(v0)*random[b,i,1]
            for j in range(L):
                theta=2.*pi/S+a[b,i,j]
                s=sin(theta);c=cos(theta)
                work[j,0]=x;work[j,1]=xx;work[j,2]=xp
                work[j,6]=c;work[j,7]=s
                work[j,8]=tmpx;work[j,9]=pp;work[j,10]=p
                if j%2==0:
                    o=y[b,i,j//2]-tmpx
                    if simulate:o-=sig*random[b,i,2+L+j//2]
                    Q=xx+sig*sig
                    e=(o-x)/Q
                    u=xx/Q;v=xp/Q
                    work[j,3]=e;work[j,4]=u;work[j,5]=v
                    x+=xx*e;p+=xp*e
                    pp-=xp*v;xp-=xp*u;xx-=xx*u
                else:
                    work[j,3]=0.;work[j,4]=0.;work[j,5]=0.
                if simulate:
                    pv=decay*tmpp+sqrt(var)*random[b,i,2+j]
                    tmpx,tmpp=c*tmpx+s*pv,c*pv-s*tmpx
                x,p=c*x+s*decay*p,c*decay*p-s*x
                xp*=decay;pp=pp*decay*decay+var
                aa=c*xx+s*xp
                be=c*xp+s*pp
                de=c*pp-s*xp
                xx,xp,pp=c*aa+s*be,c*be-s*aa,c*de-s*(c*xp-s*xx)
            f=0.;h=0.
            for j in range(L-1,-1,-1):
                c=work[j,6];s=work[j,7]
                f,h=c*f-s*h,decay*(s*f+c*h)
                f+=work[j,3]-work[j,4]*f-work[j,5]*h
                out[b,i,j]=work[j,0]+work[j,1]*f+work[j,2]*h+work[j,8]
    return out
def source(y,d,mode,seed):
    n,N,K=y.shape[:3]
    if mode=='carrier':
        z=replay.measured(y)
        carrier=np.sqrt(2.)*np.exp(2j*np.pi*np.arange(S)/S)
        return (z[...,None]*carrier).real.reshape(n,N,K*S)
    obs=y.reshape(n,N,-1)
    if mode=='interp':
        q=np.zeros_like(d['a'])
        q[:,:,::2]=obs
        q[:,:,1:-1:2]=.5*(obs[:,:,:-1]+obs[:,:,1:])/np.cos(2.*np.pi/S)
        return q
    if mode not in ('smooth','sample'):raise ValueError(mode)
    sim=mode=='sample'
    noise=np.random.default_rng(seed+1).normal(size=(n,N,K*(P+S)+2))if sim else np.zeros((1,1,1))
    return _conditional(obs,d['a'],d['D'],d['G'],d['sigma'],1.,noise,sim)
@njit
def _increment(a,G,q,A,lam):
    n,N,L=q.shape
    out=np.zeros((n,N,L//2));x=np.empty(N);p=np.empty(N);v=np.empty(N)
    decay=np.empty(N)
    for b in range(n):
        x.fill(0.);p.fill(0.)
        for i in range(N):decay[i]=exp(-2.*G[b,i]/S)
        for j in range(L):
            for i in range(N):
                if j%2==0:out[b,i,j//2]=x[i]
                kick=0.
                for m in range(N):kick+=A[b,i,m]*(q[b,m,j]+x[m])
                v[i]=decay[i]*(p[i]-DT/S*lam*(.5 if j==0 else 1.)*kick)
            for i in range(N):
                phi=2.*pi/S+a[b,i,j]
                c=cos(phi);s=sin(phi)
                x[i],p[i]=c*x[i]+s*v[i],c*v[i]-s*x[i]
    return out
def apply_force(y,d,q,A,lam):
    return y+_increment(d['a'],d['G'],q,A,lam).reshape(y.shape)
def synthesize(y,A,cal,seed,lam=1.,mode='sample'):
    d=draw(y,cal,seed)
    q=source(y,d,mode,seed)
    return apply_force(y,d,q,A,lam)
def bridge_pair(y,cal,seed,mode='sample',h=DT):
    d=draw(y,cal,seed)
    q=source(y,d,mode,seed)
    A=np.broadcast_to(np.array([[0.,1.],[1.,0.]]),(len(y),2,2))
    ps=apply_force(y,d,q,A,h)
    ns=apply_force(y,d,q,A,-h)
    return (summaries(ps,cal)[0]-summaries(ns,cal)[0])/(2.*h)
