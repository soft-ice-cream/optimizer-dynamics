"""Full-microstep conditional Gaussian transport with low rank updates.

Rather than leaving the orthogonal complement of a frozen response
unchanged, use a physical adjoint to match all 96 or 128 independent
innovations. The posterior covariance differs from identity in at most
eight directions, even though those directions can change by endpoint.
"""
from common import np
from math import sqrt,log
from scipy.special import logsumexp,softmax
from period_core import njit,S,quadrature
from ends_audit_direct import INNER,OUTER
import ends_geo_pf_laplace as lap
from ends_geo_pf_smooth import (chart,flow,dual,anchor,paired,FULL,
                                _initial,_exact,tangent)

@njit
def _guides(owner,slot,obs,r,phase,m,eps,coef,prior_mu,sweeps,atten,bridge):
    n=2*len(owner);K=obs.shape[1]
    mu=np.zeros((n,K,4));V=np.zeros((n,K,4,4))
    X=np.empty((K,4));xi0=np.zeros((n,K,2,S));clk0=np.zeros_like(xi0)
    Y=np.empty(8);J=np.empty((8,5));B=np.empty((K,8,2,2,S))
    grad=np.empty((K,8,6));kappa=np.zeros((K,4))
    pred=np.empty(4);u=np.empty(8)
    for j in range(n):
        p=j//2;i=owner[p];t=j%2;h=slot[p,t]
        sign=1.-2.*t
        for k in range(K):
            for a in range(4):X[k,a]=prior_mu[j,k,a]
        for it in range(sweeps):
            if it:
                for b in range(4):
                    v=mu[j,0,b]
                    if b%2==0:v=min(OUTER,max(INNER,v))
                    X[0,b]=v
                for k in range(K):
                    for a in range(8):
                        v=grad[k,a,0]
                        for l in range(4):v-=grad[k,a,l+1]*X[k,l]
                        u[a]=v
                    for l in range(2):
                        for q in range(S):
                            v=y=0.
                            for a in range(8):
                                v+=B[k,a,0,l,q]*u[a]
                                y+=B[k,a,1,l,q]*u[a]
                            xi0[j,k,l,q]=v;clk0[j,k,l,q]=y
                    if h[6]>.5:
                        for q in range(S):clk0[j,k,1,q]=clk0[j,k,0,q]
                    if k+1<K:
                        _exact(X[k],h,xi0[j,k],clk0[j,k],m,eps,phase[i,k],phase[i,k+1],
                               r[i,k],sign,k==0,coef,pred,X[k+1])
            for k in range(K-1,-1,-1):
                last=k+1==K;kk=k if last else k+1
                lap._block(X[k],h,m,eps,phase[i,k],phase[i,kk],r[i,k],sign,k==0,coef,
                           xi0[j,k],clk0[j,k],atten,bridge,0.,Y,J,B[k])
                # h[4] already enters the actual step. Set the working
                # detuning displacement to zero and ignore its derivative.
                lap._message(Y,J,B[k],X[k],xi0[j,k],clk0[j,k],0.,obs[i,k],h,r[i,k],
                             mu[j,kk],V[j,kk],kappa[kk],last,mu[j,k],V[j,k],kappa[k],grad[k])
    return mu,V,xi0,clk0

@njit
def _whiten(Y,B,obs,nmu,nV,scale,last,xbar,cbar,A,d):
    # d - A eta, whitened by sensor noise and the next backward message.
    count=4 if last else 8
    for j in range(8):
        if j>=count:
            A[j,:]=0.;d[j]=0.
            continue
        w=(obs[j] if j<4 else nmu[j-4])-Y[j]
        for l in range(2):
            for t in range(S):
                a=B[j,0,l,t];b=B[j,1,l,t]
                w+=a*xbar[l,t]+b*cbar[l,t]
                A[j,l*S+t]=a
                A[j,(2+l)*S+t]=b
        if j<4:
            sd=scale[j]
        else:
            for k in range(4,j):
                v=nV[j-4,k-4]
                w-=v*d[k]
                for l in range(4*S):A[j,l]-=v*A[k,l]
            sd=nV[j-4,j-4]
        d[j]=w/sd
        for l in range(4*S):A[j,l]/=sd

@njit
def _mean(A,d,L,mean):
    C=np.empty((8,8));u=np.empty(8);v=np.empty(8)
    for j in range(8):
        for k in range(j+1):
            w=1. if j==k else 0.
            for l in range(4*S):w+=A[j,l]*A[k,l]
            C[j,k]=w
    tangent._chol8(C,L)
    tangent._lower(L,d,u)
    tangent._upper(L,u,v)
    for l in range(4*S):
        w=0.
        for j in range(8):w+=A[j,l]*v[j]
        mean[l]=w

@njit
def _triangular(A,mean,z,u,plant):
    # Implicit Cholesky of I + A^T A. Column j has diagonal p_j,
    # and entry A[:,i]^T beta_j for i > j. Posterior precision has
    # rank-eight departure from identity. No 128 by 128 solve.
    G=np.eye(8);beta=np.empty((4*S,8));p=np.empty(4*S)
    acc=np.zeros(8)
    for j in range(4*S):
        w=1.
        for k in range(8):
            a=0.
            for t in range(8):a+=G[k,t]*A[t,j]
            beta[j,k]=a
            w+=a*A[k,j]
        p[j]=sqrt(w)
        for k in range(8):beta[j,k]/=p[j]
        for k in range(8):
            for t in range(8):G[k,t]-=beta[j,k]*beta[j,t]
    adj=0.
    for j in range(4*S-1,-1,-1):
        a=0.
        for k in range(8):a+=acc[k]*beta[j,k]
        if plant:
            x=z[j]-mean[j]
            u[j]=p[j]*x+a
        else:
            x=(u[j]-a)/p[j]
            z[j]=mean[j]+x
        for k in range(8):acc[k]+=x*A[k,j]
        adj+=.5*(u[j]*u[j]-z[j]*z[j])-log(p[j])
    return adj

@njit
def _symmetric(A,mean,z,u,plant):
    C=np.empty((8,8));v=np.empty(8);b=np.empty(8)
    for j in range(8):
        a=0.
        for l in range(4*S):
            a+=A[j,l]*((z[l]-mean[l])if plant else u[l])
        v[j]=a
        for k in range(j+1):
            a=1. if j==k else 0.
            for l in range(4*S):a+=A[j,l]*A[k,l]
            C[j,k]=a;C[k,j]=a
    vals,W=np.linalg.eigh(C)
    adj=0.
    for j in range(8):
        s=sqrt(vals[j])
        a=0.
        for k in range(8):a+=W[k,j]*v[k]
        b[j]=a/(1.+s) if plant else -a/(s*(1.+s))
        adj-=log(s)
    for j in range(8):
        a=0.
        for k in range(8):a+=W[j,k]*b[k]
        v[j]=a
    for l in range(4*S):
        a=0.
        for j in range(8):a+=A[j,l]*v[j]
        if plant:u[l]=z[l]-mean[l]+a
        else:z[l]=mean[l]+u[l]+a
        adj+=.5*(u[l]*u[l]-z[l]*z[l])
    return adj

@njit
def _auxiliary(A,d,L,z,u,v,plant):
    # v holds a fresh independent N(0,I) if replaying the exact endpoint.
    # Otherwise v is the reference auxiliary noise used with u.
    p=np.empty(8);b=np.empty(8);a=np.empty(8)
    for j in range(8):
        w=d[j]
        if plant:
            for k in range(j+1):w-=L[j,k]*v[k]
        else:
            w-=v[j]
            for k in range(4*S):w-=A[j,k]*u[k]
        p[j]=w
    tangent._lower(L,p,b)
    tangent._upper(L,b,a)
    for k in range(4*S):
        w=0.
        for j in range(8):w+=A[j,k]*a[j]
        if plant:u[k]=z[k]-w
        else:z[k]=u[k]+w
    tangent._lower(L,d,b)
    adj=0.
    for j in range(8):
        w=d[j]
        for k in range(4*S):w-=A[j,k]*z[k]
        if plant:v[j]=w-a[j]
        adj+=.5*(w*w-b[j]*b[j])-log(L[j,j])
    return adj


@njit
def _pack(X,C,z):
    for l in range(2):
        for j in range(S):
            z[l*S+j]=X[l,j]
            z[(2+l)*S+j]=C[l,j]

@njit
def _unpack(z,shared,X,C):
    for l in range(2):
        for j in range(S):
            X[l,j]=z[l*S+j]
            C[l,j]=z[(2 if shared else 2+l)*S+j]

@njit
def _walk(owner,slot,m,eps,obs,phase,r,coef,scale,mu,V,xi0,clk0,x0,wt,side,
          retained,Xin,Cin,aux,method,iterations,atten,bridge,replay):
    n=len(owner);K=obs.shape[1]
    values=np.empty((n,2));X=np.empty((2,S));C=np.empty((2,S))
    Y=np.empty(8);J=np.empty((8,5));B=np.empty((8,2,2,S))
    A=np.empty((8,4*S));mean=np.empty(4*S);d=np.empty(8);L=np.zeros((8,8))
    u=np.empty(4*S);v=np.empty(8);z=np.empty(4*S)
    x=np.empty((2,4));nextx=np.empty(4)
    T=np.empty(4);tmp=np.empty(4)
    shape=(n if replay else 1,K,2,2,S)
    Xpath=np.empty(shape);Cpath=np.empty(shape);apath=np.empty((n if replay else 1,K,8))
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
            if retained[p]:_pack(Xin[p,k],Cin[p,k],z)
            else:_pack(Xin[p,k],Cin[p,k],u)
            for b in range(8):v[b]=aux[p,k,b]
            for a in range(2):
                t=side[p] if a==0 else 1-side[p]
                j=2*p+t;h=slot[p,t];sign=1.-2.*t
                plant=a==0 and retained[p]
                for it in range(iterations):
                    if it==0:
                        X[:,:]=xi0[j,k]
                        C[:,:]=clk0[j,k]
                    else:_unpack(mean,h[6]>.5,X,C)
                    lap._block(x[t],h,m,eps,phase[i,k],phase[i,kk],r[i,k],sign,k==0,
                               coef,X,C,atten,bridge,0.,Y,J,B)
                    _whiten(Y,B,obs[i,k],mu[j,kk],V[j,kk],scale[j,k],last,X,C,A,d)
                    _mean(A,d,L,mean)
                if method==0:adj=_triangular(A,mean,z,u,plant)
                elif method==1:adj=_symmetric(A,mean,z,u,plant)
                else:adj=_auxiliary(A,d,L,z,u,v,plant)
                _unpack(z,h[6]>.5,X,C)
                if replay:
                    Xpath[p,k,t]=X
                    Cpath[p,k,t]=C
                    if a==1:
                        # Auxiliary draw that inverts the second endpoint.
                        for b in range(8):
                            w=v[b]
                            for l in range(4*S):w+=A[b,l]*u[l]
                            T0=0.
                            for l in range(b):T0+=L[b,l]*apath[p,k,l]
                            apath[p,k,b]=(w-T0)/L[b,b]
                _exact(x[t],h,X,C,m,eps,phase[i,k],phase[i,kk],r[i,k],
                       sign,k==0,coef,Y[:4],nextx)
                for b in range(4):
                    sd=scale[j,k,b]
                    adj-=log(sd)+.5*((obs[i,k,b]-Y[b])/sd)**2
                    x[t,b]=nextx[b]
                values[p,t]+=adj
    return values,Xpath,Cpath,apath

def particles(state,rng,*,truth=None,count=1,pool=1,sweeps=2,iterations=1,method='symmetric',
              atten=0.,bridge=1.,
              schedule=FULL,knots=9,temperature=1.,static_floor=1.e-4,replay=False):
    kind={"triangular":0,"symmetric":1,"auxiliary":2}[method]
    n,K=state['p']['obs'].shape[:2]
    if count<1 or pool<1 or sweeps<1 or iterations<1.:raise ValueError('Invalid smoothing options.')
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
    guide=_guides(owner,s,p['obs'],p['r'],p['phase'],m,eps,coef,b[3],sweeps,float(atten),float(bridge))
    aux=rng.standard_normal((total,K,8))
    if truth is not None and 'aux' in truth:aux[retained]=truth['aux']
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
    a,Xpath,Cpath,apath=_walk(owner,s,m,eps,p['obs'],p['phase'],p['r'],coef,b[2],
                              *guide,x,wt,side,retained,X,C,aux,kind,iterations,
                              float(atten),float(bridge),replay)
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
        out.update(X=Xpath,C=Cpath,s=s,x=exposed,Z=Z,owner=owner,jac=jac,physical=a,aux=apath)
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
