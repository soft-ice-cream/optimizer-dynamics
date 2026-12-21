"""Conditional SMC on paired physical endpoint trajectories.

The first particle is an exact retained trajectory from the endpoint
experiment. The remaining particles use normalized Gaussian guides.
Multinomial resampling, if enabled, retains the first genealogy. The
posterior probability of the true terminal index is the final normalized
weight. A conditionally unbiased label is given by the weighted signs.

No resampling with policy='proposal' is the balanced trajectory proposal
of ends_geo_bound_dual, factorized by physical periods.
"""
from common import np
from math import sqrt,log,cos,sin
from period_core import njit,S,quadrature
from posterior_gate import AMP
from ends_audit_direct import INNER,OUTER
from scipy.special import softmax,logsumexp
import ends_feedback as feedback
import ends_geo_bound_chart as chart
import ends_geo_bound_dual as dual
import ends_geo_bound_flow as flow
import ends_geo_bound_tangent as tangent
from ends_geo_bound_recenter import _exact

@njit
def _shift(x,h,m,eps,n,P,frac,alt,U,W):
    """Feedback in ends_feedback._both with strength=1 and cap=1."""
    X=np.empty(2,np.complex128);d=np.empty_like(X)
    unit=np.empty_like(X);dp=np.empty_like(X);dr=np.empty_like(X)
    lft=np.empty_like(X);rgt=np.empty_like(X);G0=np.empty_like(X);G1=np.empty_like(X)
    heat=np.empty(2);rho=np.empty(2);nu=np.empty(2)
    scale=np.empty(2);clock=np.empty(2)
    root=sqrt(eps/S);both=h[6]>.5
    for l in range(2):
        a=2*l
        first=x[0,a]*complex(cos(x[0,a+1]),sin(x[0,a+1]))
        second=x[1,a]*complex(cos(x[1,a+1]),sin(x[1,a+1]))
        X[l]=.5*(first+second)
        d[l]=.5*(first-second)/AMP
        heat[l]=h[l]*h[l+2]
        nu[l]=h[5]*(1. if l==0 else float(m))
        scale[l]=sqrt(2.*heat[l]*(eps/S))
    feedback.gradient(X,d,n,m,eps,heat,nu,h[7:],both,P,lft,rgt,unit,rho,
                      clock,dp,dr,G0,G1,True,True,True)
    norm=0.
    for j in range(S):
        for l in range(2):
            delta=G0[l]-G1[l]
            G=G1[l]+frac[j]*delta+alt[l,j]*delta.conjugate()
            U[l,j]=scale[l]*(G.conjugate()*P[l,j]).real
            W[l,j]=root*nu[l]*(X[l].conjugate()*G).imag
            norm+=U[l,j]**2
        if both:
            W[0,j]+=W[1,j]
            W[1,j]=W[0,j]
            norm+=W[0,j]**2
        else:norm+=W[0,j]**2+W[1,j]**2
    radius=AMP*sqrt(norm)
    if radius>1.:
        for l in range(2):
            for j in range(S):
                U[l,j]/=radius
                W[l,j]/=radius

@njit
def _condition(x,h,X,C,m,eps,phase,pnext,rho,sign,first,coef,L,R,scale,
               obs,mu,V,Q,A,d,nmu,nV,last,iters,inflate,draw):
    """Sample or score a single microstep block. Return log(phi/q)."""
    z=np.empty(8);step=np.empty(8);z1=np.empty(8)
    ex=np.empty((2,S));ec=np.empty((2,S));xx=np.empty((2,S));cc=np.empty((2,S))
    Y=np.empty(8);J=np.empty((8,8));P=np.zeros((8,8))
    tangent._project(h,R,X,C,z,ex,ec)
    tangent._start(x,mu,V,Q,A,d,last,L,step)
    for _ in range(iters):
        tangent._assemble(R,ex,ec,step,xx,cc)
        tangent._tangent(x,h,xx,cc,m,eps,phase,pnext,rho,sign,first,coef,R,Y,J)
        tangent._fit(Y,J,scale,obs,nmu,nV,last,step,P,inflate)
    if draw:
        tangent._upper(P,z,z1)
        for j in range(8):z[j]=step[j]+z1[j]
        tangent._assemble(R,ex,ec,z,X,C)
    out=0.
    for j in range(8):
        v=0.
        for t in range(j,8):v+=P[t,j]*(z[t]-step[t])
        out+=.5*(v*v-z[j]*z[j])-log(P[j,j])
    return out

@njit
def _sensor(x,xx,y,obs,scale,mu,V,Q,d,nmu,nV,last):
    """Exact sensor log-likelihood times the next/current backward ratio."""
    temp=np.empty(4);u=np.empty(4)
    val=0.
    for j in range(4):
        temp[j]=x[j]-mu[j]
        val+=log(V[j,j])-log(scale[j])-.5*((y[j]-obs[j])/scale[j])**2
    val+=flow._half_norm(V,temp,u)
    if not last:
        for j in range(4):
            temp[j]=xx[j]-nmu[j]
            val+=log(Q[j,j])-log(nV[j,j])
        val+=flow._half_norm(Q,d,u)-flow._half_norm(nV,temp,u)
    return val

@njit
def _period(k,owner,idx,slot,obs,phase,r,mom,resp,m,eps,scale,mu,V,Q,A,d,
            coef,carrier,frac,alt,x,alpha,beta,weight,X,C,side,draw,iters,inflate,policy):
    """Sign proposal policy 0 = target prefix, 1 = proposal prefix."""
    K=obs.shape[1];last=k+1==K;kk=k if last else k+1
    U=np.empty((2,S));W=np.empty((2,S))
    L=np.zeros((8,8));R=np.empty((2,2,S,8))
    Y=np.empty(4);xx=np.empty(4)
    for p in range(len(owner)):
        i=owner[p];l=idx[p];h=slot[l]
        _shift(x[p],h,m,eps,K-k,carrier,frac,alt,U,W)
        tangent._basis(i,k,h,mom,resp,L,R)
        for a in range(2):
            t=side[p] if a==0 else 1-side[p]
            sign=1.-2.*t
            u=2*l+t
            if a==1:
                for b in range(2):
                    for j in range(S):
                        X[p,t,b,j]=X[p,1-t,b,j]-2.*sign*AMP*U[b,j]
                        C[p,t,b,j]=C[p,1-t,b,j]-2.*sign*AMP*W[b,j]
            adj=_condition(x[p,t],h,X[p,t],C[p,t],m,eps,phase[i,k],phase[i,kk],r[i,k],
                sign,k==0,coef,L,R,scale[u,k],obs[i,k],mu[u,k],V[u,k],Q[u,k],A[u,k],d[u,k],
                mu[u,kk],V[u,kk],last,iters,inflate,a==0 and draw[p])
            _exact(x[p,t],h,X[p,t],C[p,t],m,eps,phase[i,k],phase[i,kk],r[i,k],
                   sign,k==0,coef,Y,xx)
            g=_sensor(x[p,t],xx,Y,obs[i,k],scale[u,k],mu[u,k],V[u,k],Q[u,k],d[u,k],
                      mu[u,kk],V[u,kk],last)
            # Thermal kicks are independent. A common clock is a single
            # innovation repeated on the two modes, with one density.
            energy=0.
            for b in range(2):
                for j in range(S):
                    energy+=X[p,t,b,j]**2
                    if b==0 or h[6]<.5:energy+=C[p,t,b,j]**2
            beta[p,t]=(alpha[p,t] if policy==0 else beta[p,t])-.5*energy-adj
            alpha[p,t]+=g-.5*energy
            for j in range(4):x[p,t,j]=xx[j]
        z=np.logaddexp(alpha[p,0],alpha[p,1])
        r0=np.logaddexp(beta[p,0],beta[p,1])
        weight[p]+=z-r0
        for t in range(2):
            alpha[p,t]-=z
            beta[p,t]-=r0

def _start(state,owner,retained,rng,pool,truth):
    n=len(owner);m=state['m'];tau=state['tau'];p=state['p']
    K=p['obs'].shape[1]
    slots=np.empty((n,9));sign=np.empty(n);Z=np.empty(n)
    free=~retained
    if retained.any():
        slots[retained],sign[retained],Z[retained]=dual.discrete(state,owner[retained],rng,pool,truth)
    if free.any():
        slots[free],sign[free],Z[free]=dual.discrete(state,owner[free],rng,pool)
    b=flow._backends(np.repeat(owner,2),np.repeat(slots,2,axis=0),p['obs'],p['r'],
                      *state['G'],state['eps'],np.tile([1.,-1.],n))
    phase=p['phase'][owner,0]
    exposed=np.empty((n,2),complex)
    valid=np.ones(n,dtype=bool)
    if free.any():
        ix=2*np.flatnonzero(free)+(sign[free]<0.).astype(int)
        x0,_=flow.initial(phase[free],b[3][ix,0],b[4][ix,0],rng)
        rad=x0[:,::2];ang=x0[:,1::2]
        valid[free]=((rad>=INNER)&(rad<=OUTER)&(abs(ang-phase[free])<=np.pi)).all(1)
        exposed[free]=rad*np.exp(1j*ang)
        exposed[~valid]=1.+0j
    if retained.any():exposed[retained]=truth['x']
    # The initial map uses the clock dimension, but not the clock values.
    dummy=np.zeros((n,K,2,1));clock=dummy.copy()
    clock[slots[:,6]<.5,0,1,0]=1.
    if retained.all():base=truth['base']
    else:
        base=dual.invert(exposed,slots,dummy,clock,sign,m,tau)
        if retained.any():base[retained]=truth['base']
    a=feedback.prep(dual.package(base,slots,dummy,clock,m),m,tau)
    xp,jp=feedback.initial(a,AMP);xn,jn=feedback.initial(a,-AMP)
    error=np.max(abs(np.where(sign[:,None]>0.,xp,xn)-exposed))
    if error>1.e-9:raise ArithmeticError('Noninvertible initial map.')
    phase2=np.repeat(phase,2,axis=0)
    physical=np.stack([xp,xn],axis=1).reshape(-1,2)
    x,w=flow.initial(phase2,b[3][:,0],b[4][:,0],rng,physical)
    Zs=b[0].reshape(n,2)
    lam=(Zs-logsumexp(Zs,axis=1,keepdims=True)).ravel()
    z=np.linalg.solve(b[4][:,0],(x-b[3][:,0])[:,:,None])
    logV=np.log(np.diagonal(b[4][:,0],axis1=1,axis2=2)).sum(1)
    alpha=lam+np.column_stack([jp,jn]).ravel()-logV-.5*(z*z).sum((1,2))
    beta=alpha-w-np.log(x[:,::2]).sum(1)
    alpha=alpha.reshape(n,2);beta=beta.reshape(n,2)
    t=logsumexp(alpha,axis=1);s=logsumexp(beta,axis=1)
    alpha-=t[:,None];beta-=s[:,None]
    logw=Z+t-s
    logw[~valid]=-np.inf
    return slots,b,x.reshape(n,2,4),alpha,beta,logw,Z,physical.reshape(n,2,2)

def _truth(data,b):
    return dict(slots=chart.static(data),s=b['s'],base=b['field']['x'],
                x=np.where(b['s'][:,None]>0.,b['xp'],b['xn']),xi=data[7],clk=data[8])

@njit
def _multinomial(weights,u,flags,retain):
    n,P=weights.shape
    out=np.empty((n,P),np.int64)
    for i in range(n):
        for j in range(P):
            if flags[i]and (j!=0 or not retain):
                z=0.;l=P-1
                for k in range(P):
                    z+=weights[i,k]
                    if z>u[i,j]:
                        l=k
                        break
                out[i,j]=i*P+l
            else:out[i,j]=i*P+j
    return out

def particles(state,rng,*,truth=None,count=16,pool=16,threshold=.5,policy='proposal',
              iterations=1,inflate=1.,interval=1,replay=False):
    n,K=state['p']['obs'].shape[:2];P=count
    if P<1 or pool<1 or not 0.<=threshold<=1. or iterations<1 or inflate<=0. or interval<1:
        raise ValueError('Invalid particle filter settings.')
    if replay and threshold>0.:raise ValueError('Full-path replay requires no resampling.')
    pol={'target':0,'proposal':1}[policy]
    owner=np.repeat(np.arange(n),P)
    retained=np.zeros(n*P,dtype=bool)
    if truth is not None:retained[::P]=True
    s,b,x,alpha,beta,w,Z,exposed=_start(state,owner,retained,rng,pool,truth)
    idx=np.arange(n*P)
    m=state['m'];p=state['p']
    coef=quadrature(m);carrier=feedback.ori.carriers(m)
    frac,alt=feedback.fractions(m,'exact')
    if replay:
        Xpath=np.empty((len(owner),K,2,2,S))
        Cpath=np.empty_like(Xpath)
    count_rs=np.zeros(n);lognormalizer=np.zeros(n)
    sign=(truth['s']<0.).astype(int) if truth is not None else None
    for k in range(K):
        if P>1 and threshold>0. and k%interval==0:
            ww=w.reshape(n,P)
            prob=softmax(ww,axis=1)
            flags=(prob*prob).sum(1)>1./(P*threshold)
            if flags.any():
                sel=_multinomial(prob,rng.random((n,P)),flags,truth is not None).ravel()
                idx=idx[sel];x=x[sel];alpha=alpha[sel];beta=beta[sel]
                lognormalizer[flags]+=logsumexp(ww[flags],axis=1)-log(P)
                ww[flags]=0.
                count_rs+=flags
        # IID proposal noise on each active lineage, including copies
        # of earlier particles. Only the chosen side uses these draws.
        X=rng.standard_normal((n*P,2,2,S));C=rng.standard_normal(X.shape)
        shared=s[idx,6]>.5
        C[shared,:,1]=C[shared,:,0]
        prior=alpha if pol==0 else beta
        side=(rng.random(n*P)>=np.exp(prior[:,0])).astype(np.int64)
        if truth is not None:
            X[retained,sign]=truth['xi'][:,k]
            C[retained,sign]=truth['clk'][:,k]
            side[retained]=sign
        _period(k,owner,idx,s,p['obs'],p['phase'],p['r'],state['G'][0],state['U'],
                m,state['eps'],*b[2:],coef,carrier,frac,alt,x,alpha,beta,w,X,C,side,
                ~retained,iterations,inflate,pol)
        if replay:
            Xpath[:,k]=X;Cpath[:,k]=C
    ww=w.reshape(n,P)
    prob=softmax(ww,axis=1)
    r=np.tanh(.5*(alpha[:,0]-alpha[:,1])).reshape(n,P)
    if not np.isfinite([r,prob]).all():raise ArithmeticError('Invalid particle filter output.')
    idx=idx.reshape(n,P)
    initial=np.zeros_like(prob)
    np.add.at(initial,(np.arange(n)[:,None],idx%P),prob)
    out=dict(label=(prob*r).sum(1),raw=r[:,0],weights=prob,signs=r,
             logZ=lognormalizer+logsumexp(ww,axis=1)-log(P),logw=ww,
             neff=1./(prob*prob).sum(1),static_neff=1./(initial*initial).sum(1),
             static_count=(initial>0.).sum(1),resampled=count_rs,
             static_anchor=initial[:,0],terminal_anchor=prob[:,0])
    if replay:
        out.update(X=Xpath,C=Cpath,s=s,x=exposed,Z=Z,owner=owner)
    return out

def bank(data,m,tau,seed,*,chunk=32,bins=24,floor=.02,**options):
    """Generate independent exact weighted training labels in chunks."""
    if chunk<1:raise ValueError('Positive chunk size required.')
    rng=np.random.default_rng(seed)
    b=feedback.bundle(data,m,tau,rng,cap=1.,details=True)
    y,M,raw=feedback.draw(b)
    truth=_truth(data,b)
    out=[]
    for start in range(0,len(M),chunk):
        sl=slice(start,start+chunk)
        state=chart.prepare(y[sl],m,tau,bins=bins,floor=floor)
        out.append(particles(state,rng,truth={k:v[sl]for k,v in truth.items()},**options))
    d={k:np.concatenate([row[k]for row in out])for k in out[0]}
    d.update(y=y,M=M,replay=abs(d['raw']-raw),anchor_sign=b['s'])
    if np.max(d['replay'])>1.e-7:raise ArithmeticError('Retained posterior mismatch.')
    return d

def labels(data,m,tau,seed,**options):
    d=bank(data,m,tau,seed,**options)
    return d['y'],d['M'],d['label']

def predict(y,m,tau,seed,*,chunk=32,bins=24,floor=.02,**options):
    """Y-only random logit for deployment. The finite ensemble is biased."""
    if chunk<1:raise ValueError('Positive chunk size required.')
    rng=np.random.default_rng(seed)
    out=[]
    for start in range(0,len(y),chunk):
        state=chart.prepare(y[start:start+chunk],m,tau,bins=bins,floor=floor)
        d=particles(state,rng,**options)
        out.append(np.arctanh(np.clip(d['label'],-.999999,.999999)))
    return np.concatenate(out)
