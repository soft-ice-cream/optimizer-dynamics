"""Static nuisance transport before the common Gaussian path bridge.

Each continuous update uses an explicitly normalized piecewise-linear
conditional density. The current value of all other coordinates is fixed.
Inversion reverses the order of coordinates and exchanges endpoint signs.
The static Jacobian is evaluated analytically. No derivative of the
high-dimensional simulator is used in this transport.
"""
from common import np
from math import log
from scipy.special import softmax,logsumexp
from period_core import njit,S,quadrature
from ends_geo_pf_map import chart,flow,dual,tangent,pf,anchor,_local,_exact,_sensor,_initial

LOW=np.array([.18,.18,.055,.055,-1.3,.5,0.,.018,.018])
HIGH=np.array([.75,.75,.22,.22,1.3,1.75,1.,.16,.16])
DEFAULT=((4,.8),(7,.6),(8,.6))

def _tilt(state,h,owner,j,knots,strength,temperature,floor):
    u=np.linspace(0.,1.,knots)
    if j>=7:
        xx=np.log(LOW[j])+np.log(HIGH[j]/LOW[j])*u
        x=np.exp(xx)
    else:
        x=LOW[j]+(HIGH[j]-LOW[j])*u
        xx=np.zeros(knots)
    a=np.repeat(h,knots,axis=0)
    a[:,j]=np.tile(x,len(h))
    p=state['p']
    scores=dual._both_evidence(np.repeat(owner,knots),a,p['obs'],p['r'],
                               *state['G'],state['eps']).reshape(len(h),knots,2)
    center=.5*(scores[:,:,0]+scores[:,:,1])
    contrast=.5*(scores[:,:,0]-scores[:,:,1])
    fields=[]
    for sign in (1.,-1.):
        z=temperature*center+sign*strength*contrast+xx
        values=np.exp(np.maximum(z-np.max(z,axis=1,keepdims=True),log(floor)))
        mass=.5*(values[:,1:]+values[:,:-1])
        cum=np.column_stack([np.zeros(len(h)),np.cumsum(mass,axis=1)])
        fields.append((values/cum[:,-1:],cum/cum[:,-1:]))
    return fields

def _step(state,h,owner,j,sign,knots,strength,temperature,floor):
    if j==6 or not 0<=j<=8:raise ValueError('Only continuous nuisance coordinates.')
    fields=_tilt(state,h,owner,j,knots,strength,temperature,floor)
    (a,F),(b,G)=fields if sign>0. else fields[::-1]
    if j>=7:
        x=np.log(h[:,j]/LOW[j])/np.log(HIGH[j]/LOW[j])
    else:
        x=(h[:,j]-LOW[j])/(HIGH[j]-LOW[j])
    u=np.arange(len(h));q=x*(knots-1)
    k=np.floor(q).astype(int).clip(0,knots-2);t=q-k
    p0=a[u,k];p1=a[u,k+1]
    source=p0+(p1-p0)*t
    r=F[u,k]+.5*t*(p0+source)
    l=(G<=r[:,None]).sum(1).clip(1,knots-1)-1
    w=(r-G[u,l]).clip(min=0.)
    p0=b[u,l];p1=b[u,l+1]
    # Positive root of p0*v + .5*(p1-p0)*v^2 = w, rationalized.
    target=np.sqrt(np.maximum(p0*p0+2.*(p1-p0)*w,0.))
    v=(2.*w/(p0+target)).clip(0.,1.)
    y=(l+v)/(knots-1)
    logjac=np.log(source)-np.log(p0+(p1-p0)*v)
    if j>=7:
        logjac+=np.log(HIGH[j]/LOW[j])*(y-x)
        h[:,j]=LOW[j]*np.exp(np.log(HIGH[j]/LOW[j])*y)
    else:
        h[:,j]=LOW[j]+(HIGH[j]-LOW[j])*y
    return logjac

def paired(state,h,owner,side,*,schedule=DEFAULT,knots=9,temperature=1.,floor=1.e-4):
    """Retained h may be on either side. Return (+,-) and log |dh-/dh+|."""
    if knots<2 or not 0.<floor<1.:raise ValueError('Bad static transport.')
    n=len(h);out=np.empty((n,2,9));jac=np.zeros(n)
    for t in range(2):
        mask=side==t
        if not np.any(mask):continue
        x=h[mask].copy()
        out[mask,t]=x
        ids=owner[mask]
        z=np.zeros(len(x));s=1.-2.*t
        route=schedule if t==0 else schedule[::-1]
        for j,k in route:
            z+=s*_step(state,x,ids,j,s,knots,k,temperature,floor)
        out[mask,1-t]=x
        jac[mask]=z
    if not np.isfinite(out).all()or not np.isfinite(jac).all():
        raise ArithmeticError('Invalid static transport.')
    return out,jac

def _setup(state,owner,retained,truth,rng,pool,transport):
    n=len(owner);p=state['p']
    slots=np.empty((n,2,9));jac=np.empty(n);Z=np.empty(n)
    free=~retained
    if retained.any():
        side=(truth['s']<0.).astype(int)
        h,jac[retained]=paired(state,truth['slots'],owner[retained],side,**transport)
        slots[retained]=h
        # The planted row for a multiple-try proposal is always h_+.
        anchor0=dict(s=truth['s'],slots=h[:,0])
        _,_,Z[retained]=dual.discrete(state,owner[retained],rng,pool,anchor0)
    if free.any():
        h,_,Z[free]=dual.discrete(state,owner[free],rng,pool)
        slots[free],jac[free]=paired(state,h,owner[free],np.zeros(len(h),int),**transport)
    z0=dual._both_evidence(owner,slots[:,0].copy(),p['obs'],p['r'],*state['G'],state['eps'])
    b=flow._backends(np.repeat(owner,2),slots.reshape(-1,9),p['obs'],p['r'],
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
    alpha=b[0].reshape(n,2)+wt.reshape(n,2)-logsumexp(z0,axis=1,keepdims=True)
    alpha[:,1]+=jac
    t=logsumexp(alpha,axis=1)
    alpha-=t[:,None]
    return slots,b,x.reshape(n,2,4),alpha,Z+t,Z,jac

@njit
def _period(k,owner,idx,slot,mid,obs,phase,r,mom,resp,m,eps,mean,scale,mu,V,Q,A,d,
            coef,x,alpha,weight,X,C,side,draw,iters,inflate,rotation):
    K=obs.shape[1];last=k+1==K;kk=k if last else k+1
    L=np.zeros((8,8));R=np.empty((2,2,S,8))
    Y=np.empty(4);xx=np.empty(4)
    z=np.empty(8);step=np.empty(8);u=np.empty(8);v=np.empty(8)
    ex=np.empty((2,S));ec=np.empty((2,S));P=np.zeros((8,8))
    for p in range(len(owner)):
        i=owner[p];l=idx[p];h=mid[l]
        tangent._basis(i,k,h,mom,resp,L,R)
        chosen=side[p]
        tangent._project(h,R,X[p,chosen],C[p,chosen],z,ex,ec)
        if draw[p]:
            for j in range(8):u[j]=z[j]
        for a in range(2):
            t=chosen if a==0 else 1-chosen
            sign=1.-2.*t
            b=2*l+t
            h=slot[l,t]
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
              inflate=1.,interval=1,replay=False,rotation=1.,schedule=DEFAULT,knots=9,
              temperature=1.,static_floor=1.e-4):
    n,K=state['p']['obs'].shape[:2];P=count
    if P<1 or pool<1 or not 0.<=threshold<=1. or iterations<0 or inflate<=0. or interval<1:
        raise ValueError('Invalid particle filter settings.')
    if replay and threshold>0.:raise ValueError('Full-path replay needs no resampling.')
    if rotation not in (-1.,1.):raise ValueError('Use an orthogonal sign.')
    owner=np.repeat(np.arange(n),P)
    retained=np.zeros(n*P,dtype=bool)
    if truth is not None:retained[::P]=True
    transport=dict(schedule=schedule,knots=knots,temperature=temperature,floor=static_floor)
    s,b,x,alpha,w,Z,jac=_setup(state,owner,retained,truth,rng,pool,transport)
    mid=s.mean(1)
    if not np.all(s[:,0,6]==s[:,1,6]):raise ValueError('Clock dimension changed.')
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
            shared=(mid[idx,6]>.5)&~retained
            C[shared,0,1]=C[shared,0,0]
        if truth is not None:
            X[retained,sign]=truth['xi'][:,k]
            C[retained,sign]=truth['clk'][:,k]
        _period(k,owner,idx,s,mid,p['obs'],p['phase'],p['r'],state['G'][0],state['U'],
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
        out.update(X=Xpath,C=Cpath,s=s,x=exposed,Z=Z,owner=owner,jac=jac)
    return out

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
