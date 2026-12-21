"""Optional full-trajectory relinearization of the observation-conditioned map.

All operations selecting a Gaussian guide are deterministic functions of
(Y, h, orthogonal residual). Visible coordinates are drawn or replayed only
after those choices. The finite physical densities are restored explicitly.
"""
from common import np
from math import sqrt,sin,cos,exp,log,atan2,pi
from scipy.special import softmax,logsumexp
from period_core import njit,S,quadrature
from period_bounded import derivatives
from posterior_gate import AMP
from ends_audit_direct import INNER,OUTER
from ends_geo_pf_static import chart,flow,tangent,dual,paired,_initial,_exact,anchor

FULL=((4,.9),(7,.55),(8,.55),(0,.6),(1,.6),(2,.4),(3,.4),(5,.8))

@njit
def _linear(x,h,xi,clk,m,eps,phase,next_phase,rho,sign,first,coef,R,Y,J):
    """Physical period and the derivative in 4 state and 8 noise directions."""
    dt=eps/S
    q=np.empty(2);p=np.empty(2);g=np.empty(2);b=np.empty(2)
    dq=np.zeros((2,12));dp=np.zeros((2,12));df=np.empty((2,12))
    for l in range(2):
        q[l]=sqrt(2.)*x[2*l]*cos(x[2*l+1])
        p[l]=-sqrt(2.)*x[2*l]*sin(x[2*l+1])
        dq[l,2*l]=sqrt(2.)*cos(x[2*l+1])
        dp[l,2*l]=-sqrt(2.)*sin(x[2*l+1])
        dq[l,2*l+1]=p[l]
        dp[l,2*l+1]=-q[l]
        g[l]=exp(-2.*h[2+l]*dt);b[l]=sqrt(h[l]*(1.-g[l]*g[l]))
    Y[:]=0.;J[:,:]=0.
    for s in range(S):
        f=derivatives(q[0],q[1],m)
        step=sign*AMP*dt*(.5 if first and s==0 else 1.)
        for t in range(12):
            df[0,t]=f[2]*dq[0,t]+f[3]*dq[1,t]
            df[1,t]=f[3]*dq[0,t]+f[4]*dq[1,t]
        for l in range(2):
            z=coef[l,0,s];w=coef[l,1,s]
            Y[2*l]+=z*q[l];Y[2*l+1]+=w*q[l]
            speed=1. if l==0 else float(m)
            nu=sqrt(dt)*speed*h[5]
            a=2.*pi*speed/S+(h[4]*dt if l==1 else 0.)+nu*clk[l,s]
            c=cos(a);u=sin(a)
            pm=g[l]*(p[l]-step*f[l])+b[l]*xi[l,s]
            q[l],p[l]=c*q[l]+u*pm,c*pm-u*q[l]
            for t in range(12):
                J[2*l,t]+=z*dq[l,t];J[2*l+1,t]+=w*dq[l,t]
                v=g[l]*(dp[l,t]-step*df[l,t])+b[l]*R[0,l,s,t]
                ang=nu*R[1,l,s,t]
                old=dq[l,t]
                dq[l,t]=c*old+u*v+p[l]*ang
                dp[l,t]=c*v-u*old-q[l]*ang
    for l in range(2):
        j=2*l
        v=Y[j];w=Y[j+1]
        c=cos(phase[l]);u=sin(phase[l])
        Y[j]=c*v+u*w
        Y[j+1]=phase[l]+(c*w-u*v)/rho[l]
        r=Y[4+j]=sqrt(.5*(q[l]**2+p[l]**2))
        z=atan2(-p[l],q[l])-next_phase[l]
        Y[5+j]=next_phase[l]+atan2(sin(z),cos(z))
        for t in range(12):
            v=J[j,t];w=J[j+1,t]
            J[j,t]=c*v+u*w
            J[j+1,t]=(c*w-u*v)/rho[l]
            J[4+j,t]=(q[l]*dq[l,t]+p[l]*dp[l,t])/(2.*max(r,1.e-8))
            J[5+j,t]=(p[l]*dq[l,t]-q[l]*dp[l,t])/(2.*max(r*r,1.e-16))


@njit
def _message(Y,J,x,z,scale,obs,nmu,nV,last,mu,V,st,reg,P,ridge):
    """Exact normalized Gaussian conditional in an affine local state-space model."""
    H=np.zeros((8,13));W=np.empty((8,8));L=np.zeros((8,8))
    t=np.empty(8);B=np.empty((8,5));C=np.empty((8,8))
    count=4 if last else 8
    for j in range(count):
        u=(obs[j] if j<4 else nmu[j-4])-Y[j]
        for k in range(4):u+=J[j,k]*x[k]
        for k in range(8):u+=J[j,k+4]*z[k]
        H[j,0]=u
        for k in range(12):H[j,k+1]=J[j,k]
        if j<4:
            sd=scale[j]
        else:
            for k in range(4,j):
                f=nV[j-4,k-4]
                for l in range(13):H[j,l]-=f*H[k,l]
            sd=nV[j-4,j-4]
        for k in range(13):H[j,k]/=sd
    for j in range(8):
        for k in range(j+1):
            a=1. if j==k else 0.
            b=a
            for l in range(8):
                a+=H[j,l+5]*H[k,l+5]
                b+=H[l,j+5]*H[l,k+5]
            W[j,k]=a
            C[j,k]=b
    tangent._chol8(W,L)
    tangent._chol8(C,P)
    for j in range(5):
        tangent._lower(L,H[:,j],t)
        tangent._upper(L,t,B[:,j])
    for j in range(8):
        a=0.
        for l in range(8):a+=H[l,5+j]*B[l,0]
        st[j]=a
        for k in range(4):
            a=0.
            for l in range(8):a+=H[l,5+j]*B[l,k+1]
            reg[j,k]=a
    D=np.empty((4,4));G=np.empty((4,4));rhs=np.empty(4);v=np.empty(4)
    for j in range(4):
        a=ridge*x[j]
        for l in range(8):a+=H[l,1+j]*B[l,0]
        rhs[j]=a
        for k in range(j+1):
            a=ridge if j==k else 0.
            for l in range(8):a+=H[l,1+j]*B[l,1+k]
            D[j,k]=a
    flow._chol(D,G)
    flow._solve(G,rhs,mu)
    for j in range(4):
        for k in range(4):v[k]=1. if j==k else 0.
        flow._solve(G,v,D[:,j])
    flow._chol(D,V)

@njit
def _project(owner,mid,mom,resp,X,C):
    n,K=X.shape[:2]
    z=np.empty((n,K,8));ex=np.empty_like(X);ec=np.empty_like(C)
    R=np.empty((n,K,2,2,S,8));L=np.zeros((8,8))
    for p in range(n):
        h=mid[p];i=owner[p]
        for k in range(K):
            tangent._basis(i,k,h,mom,resp,L,R[p,k])
            tangent._project(h,R[p,k],X[p,k],C[p,k],z[p,k],ex[p,k],ec[p,k])
    return z,ex,ec,R

@njit
def _predict(st,reg,x,z):
    for j in range(8):
        a=st[j]
        for l in range(4):a-=reg[j,l]*x[l]
        z[j]=a

@njit
def _pilot(owner,slot,m,eps,obs,phase,r,coef,ex,ec,R,scale,prior_mu,sweeps,ridge):
    """Choose all backward messages without access to the retained visible z."""
    n=2*len(owner);K=obs.shape[1]
    mu=np.zeros((n,K,4));V=np.zeros((n,K,4,4));st=np.empty((n,K,8))
    reg=np.empty((n,K,8,4));P=np.zeros((n,K,8,8))
    XX=np.empty((K,4));ZZ=np.zeros((K,8))
    Y=np.empty(8);J=np.empty((8,12));Y0=np.empty(4)
    X=np.empty((2,S));C=np.empty((2,S))
    T=np.zeros((2,2,S,12))
    for j in range(n):
        p=j//2;i=owner[p];t=j%2;h=slot[p,t]
        sign=1.-2.*t
        for k in range(K):
            for b in range(4):XX[k,b]=prior_mu[j,k,b]
        ZZ[:,:]=0.
        for it in range(sweeps):
            if it:
                for b in range(4):XX[0,b]=mu[j,0,b]
                for l in range(2):
                    b=2*l
                    XX[0,b]=min(OUTER,max(INNER,XX[0,b]))
                for k in range(K):
                    _predict(st[j,k],reg[j,k],XX[k],ZZ[k])
                    if k+1<K:
                        tangent._assemble(R[p,k],ex[p,k],ec[p,k],ZZ[k],X,C)
                        _exact(XX[k],h,X,C,m,eps,phase[i,k],phase[i,k+1],
                               r[i,k],sign,k==0,coef,Y0,XX[k+1])
            for k in range(K-1,-1,-1):
                last=k+1==K;kk=k if last else k+1
                T[:,:,:,4:]=R[p,k]
                tangent._assemble(R[p,k],ex[p,k],ec[p,k],ZZ[k],X,C)
                _linear(XX[k],h,X,C,m,eps,phase[i,k],phase[i,kk],r[i,k],
                        sign,k==0,coef,T,Y,J)
                _message(Y,J,XX[k],ZZ[k],scale[j,k],obs[i,k],mu[j,kk],V[j,kk],last,
                         mu[j,k],V[j,k],st[j,k],reg[j,k],P[j,k],ridge)
    return mu,V,st,reg,P

@njit
def _walk(owner,slot,m,eps,obs,phase,r,coef,visible,ex,ec,R,scale,mu,V,st,reg,P,
          x0,wt,side,retained,local,replay):
    n=len(owner);K=obs.shape[1]
    reference=np.empty((n,K,8))
    values=np.empty((n,2));X=np.empty((2,S));C=np.empty((2,S))
    Y=np.empty(8);J=np.empty((8,8));A=np.zeros((8,8))
    u=np.empty(8);v=np.empty(8);step=np.empty(8);z=np.empty(8)
    x=np.empty((2,4));nextx=np.empty(4)
    T=np.empty(4);tmp=np.empty(4)
    shape=(n if replay else 1,K,2,2,S)
    Xpath=np.empty(shape);Cpath=np.empty(shape)
    for p in range(n):
        i=owner[p]
        for t in range(2):
            j=2*p+t
            score=wt[j]
            for b in range(4):
                x[t,b]=x0[j,b]
                T[b]=x0[j,b]-mu[j,0,b]
                score+=log(V[j,0,b,b])
            values[p,t]=score+flow._half_norm(V[j,0],T,tmp)
        for k in range(K):
            last=k+1==K;kk=k if last else k+1
            if not retained[p]:
                for l in range(8):u[l]=visible[p,k,l]
            for a in range(2):
                t=side[p] if a==0 else 1-side[p]
                j=2*p+t;h=slot[p,t];sign=1.-2.*t
                _predict(st[j,k],reg[j,k],x[t],step)
                if local:
                    tangent._assemble(R[p,k],ex[p,k],ec[p,k],step,X,C)
                    tangent._tangent(x[t],h,X,C,m,eps,phase[i,k],phase[i,kk],r[i,k],
                                     sign,k==0,coef,R[p,k],Y,J)
                    tangent._fit(Y,J,scale[j,k],obs[i,k],mu[j,kk],V[j,kk],last,step,A,1.)
                else:
                    for b in range(8):
                        for l in range(b+1):A[b,l]=P[j,k,b,l]
                if a==0 and retained[p]:
                    for b in range(8):
                        z[b]=visible[p,k,b]
                        v[b]=z[b]-step[b]
                    for b in range(8):
                        q=0.
                        for l in range(b,8):q+=A[l,b]*v[l]
                        u[b]=q
                else:
                    tangent._upper(A,u,v)
                    for l in range(8):z[l]=step[l]+v[l]
                adj=0.
                for l in range(8):adj+=.5*(u[l]*u[l]-z[l]*z[l])-log(A[l,l])
                tangent._assemble(R[p,k],ex[p,k],ec[p,k],z,X,C)
                if replay:
                    Xpath[p,k,t]=X
                    Cpath[p,k,t]=C
                _exact(x[t],h,X,C,m,eps,phase[i,k],phase[i,kk],r[i,k],
                       sign,k==0,coef,Y[:4],nextx)
                for b in range(4):
                    sd=scale[j,k,b]
                    adj-=log(sd)+.5*((obs[i,k,b]-Y[b])/sd)**2
                    x[t,b]=nextx[b]
                values[p,t]+=adj
            for j in range(8):reference[p,k,j]=u[j]
    return values,Xpath,Cpath,reference

def particles(state,rng,*,truth=None,count=1,pool=1,sweeps=1,local=True,ridge=1.e-7,
              schedule=FULL,knots=9,temperature=1.,static_floor=1.e-4,replay=False):
    n,K=state['p']['obs'].shape[:2]
    if count<1 or pool<1 or sweeps<1 or ridge<0.:raise ValueError('Invalid smoothing options.')
    p=state['p'];m=state['m'];eps=state['eps'];coef=quadrature(m)
    owner=np.repeat(np.arange(n),count)
    total=len(owner)
    retained=np.zeros(total,dtype=bool)
    if truth is not None:retained[::count]=True
    free=~retained;side=np.zeros(total,dtype=np.int64)
    X=np.empty((total,K,2,S));C=np.empty_like(X)
    tr=dict(schedule=schedule,knots=knots,temperature=temperature,floor=static_floor)
    s=np.empty((total,2,9));jac=np.empty(total);Z=np.empty(total)
    if truth is not None:
        side[retained]=(truth['s']<0.).astype(int)
        s[retained],jac[retained]=paired(state,truth['slots'],owner[retained],side[retained],**tr)
        h0=dict(s=truth['s'],slots=s[retained,0])
        _,_,Z[retained]=dual.discrete(state,owner[retained],rng,pool,h0)
        X[retained]=truth['xi'];C[retained]=truth['clk']
    if free.any():
        h,_,Z[free]=dual.discrete(state,owner[free],rng,pool)
        s[free],jac[free]=paired(state,h,owner[free],side[free],**tr)
        X[free]=rng.standard_normal((free.sum(),K,2,S))
        C[free]=rng.standard_normal((free.sum(),K,2,S))
        shared=free&(s[:,0,6]>.5)
        C[shared,:,1]=C[shared,:,0]
    z0=dual._both_evidence(owner,s[:,0].copy(),p['obs'],p['r'],*state['G'],eps)
    b=flow._backends(np.repeat(owner,2),s.reshape(-1,9),p['obs'],p['r'],
                     *state['G'],eps,np.tile([1.,-1.],total))
    z,ex,ec,R=_project(owner,s.mean(1),state['G'][0],state['U'],X,C)
    guide=_pilot(owner,s,m,eps,p['obs'],p['phase'],p['r'],coef,ex,ec,R,b[2],b[3],sweeps,ridge)
    mu,V=guide[:2]
    phase=p['phase'][owner,0]
    x=np.empty((total*2,4));wt=np.empty(total*2)
    if retained.any():
        idx=np.flatnonzero(retained)
        ix=2*idx+side[retained];jx=2*idx+1-side[retained]
        x[ix],wt[ix],noise=_initial(mu[ix,0],V[ix,0],phase[idx],rng,truth['x'])
        x[jx],wt[jx],_=_initial(mu[jx,0],V[jx,0],phase[idx],rng,noise=noise)
    if free.any():
        ix=2*np.flatnonzero(free);jx=ix+1
        x[ix],wt[ix],noise=_initial(mu[ix,0],V[ix,0],phase[free],rng)
        x[jx],wt[jx],_=_initial(mu[jx,0],V[jx,0],phase[free],rng,noise=noise)
    a,Xpath,Cpath,_=_walk(owner,s,m,eps,p['obs'],p['phase'],p['r'],coef,z,ex,ec,R,b[2],
                        *guide,x,wt,side,retained,local,replay)
    values=a.copy()
    values[:,1]+=jac
    w=Z+logsumexp(values,axis=1)-logsumexp(z0,axis=1)
    ww=w.reshape(n,count)
    prob=softmax(ww,axis=1)
    r=np.tanh(.5*(values[:,0]-values[:,1])).reshape(n,count)
    if not np.isfinite([r,prob]).all():raise ArithmeticError('Invalid smoothed map.')
    out=dict(label=(prob*r).sum(1),raw=r[:,0],weights=prob,signs=r,logw=ww,
             logZ=logsumexp(ww,axis=1)-log(count),neff=1./(prob*prob).sum(1),
             static_anchor=prob[:,0],terminal_anchor=prob[:,0])
    if replay:
        exposed=(x[:,::2]*np.exp(1j*x[:,1::2])).reshape(-1,2,2)
        out.update(X=Xpath,C=Cpath,s=s,x=exposed,Z=Z,owner=owner,jac=jac,physical=a)
    return out

def bank(data,m,tau,seed,*,chunk=32,bins=24,floor=.02,mode='prior',**options):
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
