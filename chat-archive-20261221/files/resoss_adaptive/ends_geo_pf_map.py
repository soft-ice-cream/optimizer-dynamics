"""Observation-conditioned transport between two physical endpoint proposals.

For given Y,h, express both normalized path guides q_s in common independent
uniform and Gaussian coordinates. Invert the guide for the observed endpoint,
reuse the resulting coordinates at the opposite endpoint and evaluate both
physical likelihood ratios. In a matched linear Gaussian experiment this
eliminates all conditional variance given the nuisance h and the observations.

The guides may depend on future observations. Their normalized densities are
essential. The physical endpoint simulation itself is never linearized in
the likelihood or in the sampled anchor observation.
"""
from common import np
from math import log
from scipy.special import log_ndtr,ndtri_exp,softmax,logsumexp
from period_core import njit,S,quadrature
from period_bounded import simulate
from posterior_gate import AMP
from ends_audit_direct import INNER,OUTER
import ends_geo_pf as pf
from ends_geo_pf import feedback,chart,flow,dual,tangent,_exact,_sensor

def _interval(lo,hi):
    """Log mass of a standard Gaussian interval including either tail."""
    if not np.all(hi>lo):raise ArithmeticError('Empty Gaussian interval.')
    flip=lo>0.
    upper=log_ndtr(np.where(flip,-lo,hi))
    lower=log_ndtr(np.where(flip,-hi,lo))
    if not (upper>lower).all():raise ArithmeticError('Gaussian interval unresolved.')
    return upper+np.log(-np.expm1(lower-upper))

def _initial(mu,V,phase,rng,truth=None,noise=None):
    """Truncated Rosenblatt map or inverse with log upper/lower probabilities."""
    if truth is not None and noise is not None:raise ValueError('Choose forward or inverse.')
    n=len(mu)
    x=np.empty((n,4));z=np.empty_like(x);d=np.zeros(n)
    if truth is None and noise is None:
        u=rng.random(x.shape)
        if not ((u>0.)&(u<1.)).all():raise ArithmeticError('Uniform endpoint draw.')
        noise=np.stack([np.log(u),np.log1p(-u)],axis=-1)
    if truth is not None:
        noise=np.empty((n,4,2))
        x[:,::2]=abs(truth)
        x[:,1::2]=phase+np.angle(truth*np.exp(-1j*phase))
    for j in range(4):
        shift=mu[:,j]+(V[:,j,:j]*z[:,:j]).sum(1)
        sd=V[:,j,j]
        a,b=(INNER,OUTER) if not j%2 else (phase[:,j//2]-np.pi,phase[:,j//2]+np.pi)
        lo=(a-shift)/sd;hi=(b-shift)/sd
        mass=_interval(lo,hi);d+=mass
        if truth is None:
            left=np.logaddexp(log_ndtr(lo),mass+noise[:,j,0])
            right=np.logaddexp(log_ndtr(-hi),mass+noise[:,j,1])
            flip=right<left
            z[:,j]=np.where(flip,-1.,1.)*ndtri_exp(np.where(flip,right,left))
            x[:,j]=shift+sd*z[:,j]
            if not ((x[:,j]>=a-1.e-12)&(x[:,j]<=b+1.e-12)).all():
                raise ArithmeticError('Initial support failure.')
        else:
            z[:,j]=(x[:,j]-shift)/sd
            noise[:,j,0]=_interval(lo,z[:,j])-mass
            noise[:,j,1]=_interval(z[:,j],hi)-mass
    wt=d+np.log(x[:,::2]).sum(1)
    return x,wt,noise

def _setup(state,owner,retained,truth,rng,pool):
    n=len(owner);p=state['p']
    slots=np.empty((n,9));Z=np.empty(n)
    free=~retained
    if retained.any():
        slots[retained],_,Z[retained]=dual.discrete(state,owner[retained],rng,pool,truth)
    if free.any():
        slots[free],_,Z[free]=dual.discrete(state,owner[free],rng,pool)
    b=flow._backends(np.repeat(owner,2),np.repeat(slots,2,axis=0),p['obs'],p['r'],
                      *state['G'],state['eps'],np.tile([1.,-1.],n))
    phase=p['phase'][owner,0]
    x=np.empty((n*2,4));wt=np.empty(n*2)
    if retained.any():
        idx=np.flatnonzero(retained)
        ix=2*idx+(truth['s']<0.).astype(int)
        jx=2*idx+(truth['s']>0.).astype(int)
        x[ix],wt[ix],noise=_initial(b[3][ix,0],b[4][ix,0],phase[idx],rng,truth['x'])
        x[jx],wt[jx],_=_initial(b[3][jx,0],b[4][jx,0],phase[idx],rng,noise=noise)
    if free.any():
        ix=2*np.flatnonzero(free);jx=ix+1
        x[ix],wt[ix],noise=_initial(b[3][ix,0],b[4][ix,0],phase[free],rng)
        x[jx],wt[jx],_=_initial(b[3][jx,0],b[4][jx,0],phase[free],rng,noise=noise)
    Zs=b[0].reshape(n,2)
    alpha=Zs-logsumexp(Zs,axis=1,keepdims=True)+wt.reshape(n,2)
    t=logsumexp(alpha,axis=1)
    alpha-=t[:,None]
    return slots,b,x.reshape(n,2,4),alpha,Z+t,Z

@njit
def _local(x,h,m,eps,ph,ph1,rho,sign,first,last,coef,L,R,mean,scale,obs,
           mu,V,Q,A,d,nmu,nV,ex,ec,iters,inflate,step,P):
    """Guide covariance factor at fixed orthogonal residual."""
    Y=np.empty(8);J=np.empty((8,8))
    if iters==0:
        # Frozen linear response in the same eight directions, re-anchored
        # at the true incoming state. No nonlinear local derivative.
        for i in range(4):
            Y[i]=x[i]+mean[0,i]
            Y[i+4]=Y[i]+mean[1,i]
            for j in range(8):
                J[i,j]=L[i,j]
                J[i+4,j]=L[i,j]+L[4+i,j]
        step[:]=0.
        tangent._fit(Y,J,scale,obs,nmu,nV,last,step,P,inflate)
    else:
        xx=np.empty((2,S));cc=np.empty((2,S))
        tangent._start(x,mu,V,Q,A,d,last,L,step)
        for _ in range(iters):
            tangent._assemble(R,ex,ec,step,xx,cc)
            tangent._tangent(x,h,xx,cc,m,eps,ph,ph1,rho,sign,first,coef,R,Y,J)
            tangent._fit(Y,J,scale,obs,nmu,nV,last,step,P,inflate)

@njit
def _period(k,owner,idx,slot,obs,phase,r,mom,resp,m,eps,mean,scale,mu,V,Q,A,d,
            coef,x,alpha,weight,X,C,side,draw,iters,inflate,rotation):
    K=obs.shape[1];last=k+1==K;kk=k if last else k+1
    L=np.zeros((8,8));R=np.empty((2,2,S,8))
    Y=np.empty(4);xx=np.empty(4)
    z=np.empty(8);step=np.empty(8);u=np.empty(8);v=np.empty(8)
    ex=np.empty((2,S));ec=np.empty((2,S));P=np.zeros((8,8))
    for p in range(len(owner)):
        i=owner[p];l=idx[p];h=slot[l]
        tangent._basis(i,k,h,mom,resp,L,R)
        chosen=side[p]
        tangent._project(h,R,X[p,chosen],C[p,chosen],z,ex,ec)
        if draw[p]:
            for j in range(8):u[j]=z[j]
        for a in range(2):
            t=chosen if a==0 else 1-chosen
            sign=1.-2.*t
            b=2*l+t
            _local(x[p,t],h,m,eps,phase[i,k],phase[i,kk],r[i,k],sign,k==0,last,
                   coef,L,R,mean[b,k],scale[b,k],obs[i,k],mu[b,k],V[b,k],Q[b,k],A[b,k],d[b,k],
                   mu[b,kk],V[b,kk],ex,ec,iters,inflate,step,P)
            if draw[p] or a==1:
                if a==1 and rotation<0.:
                    for j in range(8):u[j]=-u[j]
                tangent._upper(P,u,v)
                for j in range(8):z[j]=step[j]+v[j]
                tangent._assemble(R,ex,ec,z,X[p,t],C[p,t])
            else:
                for j in range(8):
                    z0=0.
                    for b0 in range(j,8):z0+=P[b0,j]*(z[b0]-step[b0])
                    u[j]=z0
            adj=0.
            for j in range(8):adj+=.5*(u[j]*u[j]-z[j]*z[j])-log(P[j,j])
            _exact(x[p,t],h,X[p,t],C[p,t],m,eps,phase[i,k],phase[i,kk],r[i,k],
                   sign,k==0,coef,Y,xx)
            g=_sensor(x[p,t],xx,Y,obs[i,k],scale[b,k],mu[b,k],V[b,k],Q[b,k],d[b,k],
                      mu[b,kk],V[b,kk],last)
            alpha[p,t]+=g+adj
            for j in range(4):x[p,t,j]=xx[j]
        z0=np.logaddexp(alpha[p,0],alpha[p,1])
        weight[p]+=z0
        for t in range(2):alpha[p,t]-=z0

def particles(state,rng,*,truth=None,count=1,pool=1,threshold=0.,iterations=1,
              inflate=1.,interval=1,replay=False,rotation=1.):
    n,K=state['p']['obs'].shape[:2];P=count
    if P<1 or pool<1 or not 0.<=threshold<=1. or iterations<0 or inflate<=0. or interval<1:
        raise ValueError('Invalid particle filter settings.')
    if replay and threshold>0.:raise ValueError('Full-path replay needs no resampling.')
    if rotation not in (-1.,1.):raise ValueError('Use an orthogonal sign.')
    owner=np.repeat(np.arange(n),P)
    retained=np.zeros(n*P,dtype=bool)
    if truth is not None:retained[::P]=True
    s,b,x,alpha,w,Z=_setup(state,owner,retained,truth,rng,pool)
    idx=np.arange(n*P)
    m=state['m'];p=state['p']
    coef=quadrature(m)
    if replay:
        Xpath=np.empty((len(owner),K,2,2,S))
        Cpath=np.empty_like(Xpath)
        exposed=x[:,:,::2]*np.exp(1j*x[:,:,1::2])
    count_rs=np.zeros(n);lognormalizer=np.zeros(n)
    side=np.zeros(n*P,dtype=np.int64)
    if truth is not None:
        sign=(truth['s']<0.).astype(int)
        side[retained]=sign
    for k in range(K):
        if P>1 and threshold>0. and k%interval==0:
            ww=w.reshape(n,P)
            prob=softmax(ww,axis=1)
            flags=(prob*prob).sum(1)>1./(P*threshold)
            if flags.any():
                sel=pf._multinomial(prob,rng.random((n,P)),flags,truth is not None).ravel()
                idx=idx[sel];x=x[sel];alpha=alpha[sel]
                lognormalizer[flags]+=logsumexp(ww[flags],axis=1)-log(P)
                ww[flags]=0.
                count_rs+=flags
        X=np.empty((n*P,2,2,S));C=np.empty_like(X)
        if np.any(~retained):
            X[~retained,0]=rng.standard_normal(((~retained).sum(),2,S))
            C[~retained,0]=rng.standard_normal(((~retained).sum(),2,S))
            shared=(s[idx,6]>.5)&~retained
            C[shared,0,1]=C[shared,0,0]
        if truth is not None:
            X[retained,sign]=truth['xi'][:,k]
            C[retained,sign]=truth['clk'][:,k]
        _period(k,owner,idx,s,p['obs'],p['phase'],p['r'],state['G'][0],state['U'],
                m,state['eps'],*b[1:],coef,x,alpha,w,X,C,side,~retained,iterations,inflate,rotation)
        if replay:
            Xpath[:,k]=X;Cpath[:,k]=C
    ww=w.reshape(n,P)
    prob=softmax(ww,axis=1)
    r=np.tanh(.5*(alpha[:,0]-alpha[:,1])).reshape(n,P)
    if not np.isfinite([r,prob]).all():raise ArithmeticError('Invalid particle filter output.')
    idx=idx.reshape(n,P)
    initial=np.zeros_like(prob)
    np.add.at(initial,(np.arange(n)[:,None],idx%P),prob)
    out=dict(label=(prob*r).sum(1),raw=r[:,0],weights=prob,signs=r,logw=ww,
             logZ=lognormalizer+logsumexp(ww,axis=1)-log(P),
             neff=1./(prob*prob).sum(1),static_neff=1./(initial*initial).sum(1),
             static_count=(initial>0.).sum(1),resampled=count_rs,
             static_anchor=initial[:,0],terminal_anchor=prob[:,0])
    if replay:
        out.update(X=Xpath,C=Cpath,s=s,x=exposed,Z=Z,owner=owner)
    return out

def anchor(data,m,tau,rng,mode):
    if mode=='feedback':
        b=feedback.bundle(data,m,tau,rng,cap=1.,details=True)
        y,M,old=feedback.draw(b)
        truth=pf._truth(data,b)
    elif mode=='prior':
        n=len(data[0])
        sign=np.where(rng.random(n)<.5,1.,-1.)
        y=simulate(data,m,AMP*sign,tau)[0];M=np.ones(n);old=sign
        truth=dict(slots=chart.static(data),s=sign,x=(data[0]-1j*data[1])/np.sqrt(2.),
                   xi=data[7],clk=data[8])
    else:raise ValueError('Unknown anchor law.')
    return y,M,truth,old

def bank(data,m,tau,seed,*,chunk=64,bins=24,floor=.02,mode='prior',**options):
    """An exact weighted training label. The sign is retained for diagnostics only."""
    if chunk<1:raise ValueError('Positive chunk size required.')
    rng=np.random.default_rng(seed)
    y,M,truth,old=anchor(data,m,tau,rng,mode)
    out=[]
    for start in range(0,len(M),chunk):
        sl=slice(start,start+chunk)
        state=chart.prepare(y[sl],m,tau,bins=bins,floor=floor)
        out.append(particles(state,rng,truth={k:v[sl]for k,v in truth.items()},**options))
    d={k:np.concatenate([row[k]for row in out])for k in out[0]}
    d.update(y=y,M=M,anchor_sign=truth['s'],old=old)
    return d

def labels(data,m,tau,seed,**options):
    d=bank(data,m,tau,seed,**options)
    return d['y'],d['M'],d['label']

def predict(y,m,tau,seed,*,chunk=32,bins=24,floor=.02,**options):
    """Y-only random logit. Finite biased posterior estimate, no training anchor."""
    if chunk<1:raise ValueError('Positive chunk size required.')
    rng=np.random.default_rng(seed)
    out=[]
    for start in range(0,len(y),chunk):
        state=chart.prepare(y[start:start+chunk],m,tau,bins=bins,floor=floor)
        d=particles(state,rng,**options)
        out.append(np.arctanh(np.clip(d['label'],-.999999,.999999)))
    return np.concatenate(out)
