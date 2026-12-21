"""Sequential Gaussian guide for an exact finite-candidate information bound.

A four-dimensional backward message supplies an analytic normalizer at
every proposed incoming state. Forward simulation can replace the predicted
state by a nonlinear microstep state; the density ratio must then contain the
change of the next backward message.
"""
from common import np
from math import sqrt,log,sin,cos,pi,atan2,exp
from scipy.special import ndtr,ndtri
from period_core import njit,S
from period_bounded import derivatives
from posterior_gate import AMP
from ends_audit_direct import INNER,OUTER
import ends_geo_bound_chart as chart

@njit
def _chol(A,L):
    for i in range(4):
        for j in range(i+1):
            t=A[i,j]
            for k in range(j):t-=L[i,k]*L[j,k]
            if i==j:
                if not t>0.:raise ArithmeticError('Nonpositive guide covariance.')
                L[i,i]=sqrt(t)
            else:L[i,j]=t/L[j,j]

@njit
def _solve(L,x,z):
    # L L^T z = x.
    for i in range(4):
        t=x[i]
        for k in range(i):t-=L[i,k]*z[k]
        z[i]=t/L[i,i]
    for i in range(3,-1,-1):
        t=z[i]
        for k in range(i+1,4):t-=L[k,i]*z[k]
        z[i]=t/L[i,i]

@njit
def _half_norm(L,x,z):
    norm=0.
    for i in range(4):
        t=x[i]
        for k in range(i):t-=L[i,k]*z[k]
        z[i]=t/L[i,i]
        norm+=z[i]*z[i]
    return .5*norm

@njit
def _backward(obs,C,mean,mu,V,Q,A,d):
    """V and Q store lower Cholesky factors, A stores the readout regression."""
    K=len(obs)
    cov=C[K-1,0].copy();cross=np.empty((4,4))
    _chol(cov,V[K-1])
    for j in range(4):mu[K-1,j]=obs[K-1,j]-mean[K-1,0,j]
    z=np.empty(4);t=np.empty(4)
    logZ=0.
    for k in range(K-2,-1,-1):
        for j in range(4):
            d[k,j]=mu[k+1,j]-obs[k,j]-mean[k,1,j]
            for l in range(4):cross[j,l]=cov[j,l]+C[k,1,j,l]
        _chol(cross,Q[k])
        logZ-=_half_norm(Q[k],d[k],z)
        for j in range(4):
            logZ-=log(Q[k,j,j])
            for l in range(4):t[l]=C[k,2,l,j]
            _solve(Q[k],t,A[k,j])
            u=obs[k,j]-mean[k,0,j]
            for v in range(4):u-=A[k,j,v]*d[k,v]
            mu[k,j]=u
            for l in range(4):
                x=C[k,0,j,l]
                for v in range(4):x-=A[k,j,v]*C[k,2,v,l]
                cov[j,l]=x
        _chol(cov,V[k])
    return logZ

@njit
def _backends(owner,slots,obs,r,mom,drv,moves,eps,signs=None):
    n=len(owner);K=obs.shape[1]
    logZ=np.empty(n)
    scale=np.empty((n,K,4));mean=np.empty((n,K,2,4));mu=np.empty((n,K,4))
    V=np.zeros((n,K,4,4));Q=np.zeros((n,K,4,4));A=np.zeros((n,K,4,4));d=np.zeros((n,K,4))
    C=np.empty((K,3,4,4))
    for a in range(n):
        i=owner[a]
        chart._system(i,slots[a],r,mom,drv,moves,eps,C,mean[a],scale[a])
        if signs is not None:
            for k in range(K):
                for j in range(4):
                    mean[a,k,0,j]+=signs[a]*moves[i,k,0,j]
                    mean[a,k,1,j]+=signs[a]*(moves[i,k,1,j]-moves[i,k,0,j])
        logZ[a]=_backward(obs[i],C,mean[a],mu[a],V[a],Q[a],A[a],d[a])
    return logZ,mean,scale,mu,V,Q,A,d

def initial(phase,mu,V,rng,truth=None,truncate=True):
    """Autoregressive truncated Gaussian with its exact per-coordinate masses."""
    x=np.empty_like(mu);z=np.empty_like(mu)
    logmass=np.zeros(len(mu))
    if truth is not None:
        x[:,::2]=abs(truth)
        x[:,1::2]=phase+np.angle(truth*np.exp(-1j*phase))
    for j in range(4):
        loc=mu[:,j]+np.sum(V[:,j,:j]*z[:,:j],axis=1)
        sd=V[:,j,j]
        if truncate:
            a,b=(INNER,OUTER) if not j%2 else (phase[:,j//2]-pi,phase[:,j//2]+pi)
            lo=(a-loc)/sd;hi=(b-loc)/sd
            side=np.where(lo>0.,-1.,1.)
            p=ndtr(np.where(lo>0.,-hi,lo))
            q=ndtr(np.where(lo>0.,-lo,hi))
            # Tiny mass indicates an extreme proposed prior intercept. A
            # deterministic branch uses the original Gaussian for that row.
            ok=(q-p)>1.e-120
            logmass+=np.log(np.where(ok,q-p,1.))
        if truth is None:
            if truncate:
                u=p+(q-p)*rng.random(len(mu))
                z[:,j]=np.where(ok,side*ndtri(np.clip(u,1.e-300,np.nextafter(1.,0.))),
                                rng.standard_normal(len(mu)))
            else:z[:,j]=rng.standard_normal(len(mu))
            x[:,j]=loc+sd*z[:,j]
        else:z[:,j]=(x[:,j]-loc)/sd
    return x,logmass

@njit
def _innov(resp,i,k,h,xi,clk,x,y):
    for j in range(4):
        l=j//2
        d=sqrt(h[l]*h[2+l])
        u=v=c=b=0.
        for s in range(S):
            u+=resp[i,k,0,0,j,s]*xi[l,s]
            v+=resp[i,k,1,0,j,s]*clk[l,s]
            c+=resp[i,k,0,1,j,s]*xi[l,s]
            b+=resp[i,k,1,1,j,s]*clk[l,s]
        x[j]=d*u+h[5]*v
        y[j]=d*c+h[5]*b

@njit
def _advance(x,h,xi,clk,m,eps,phase,out):
    """Nonlinear free-oscillator guide. Used only to choose the next state."""
    dt=eps/S
    for l in range(2):
        j=2*l
        q=sqrt(2.)*x[j]*cos(x[j+1]);p=-sqrt(2.)*x[j]*sin(x[j+1])
        v=1. if l==0 else float(m)
        omega=2.*pi*v/S+(h[4]*dt if l==1 else 0.)
        g=exp(-2.*h[2+l]*dt);b=sqrt(h[l]*(1.-g*g))
        nu=sqrt(dt)*v*h[5]
        for s in range(S):
            a=omega+nu*clk[l,s]
            c=cos(a);w=sin(a)
            p=g*p+b*xi[l,s]
            q,p=c*q+w*p,c*p-w*q
        out[j]=sqrt(.5*(q*q+p*p))
        d=atan2(-p,q)-phase[l]
        out[j+1]=phase[l]+atan2(sin(d),cos(d))

@njit
def _coupled(x,h,xi,clk,m,eps,phase,out,sign,first):
    dt=eps/S
    q=np.empty(2);p=np.empty(2);g=np.empty(2);b=np.empty(2)
    for l in range(2):
        q[l]=sqrt(2.)*x[2*l]*cos(x[2*l+1])
        p[l]=-sqrt(2.)*x[2*l]*sin(x[2*l+1])
        g[l]=exp(-2.*h[2+l]*dt)
        b[l]=sqrt(h[l]*(1.-g[l]*g[l]))
    for s in range(S):
        v=derivatives(q[0],q[1],m)
        half=.5 if first and s==0 else 1.
        for l in range(2):
            vel=1. if l==0 else float(m)
            a=2.*pi*vel/S+(h[4]*dt if l==1 else 0.)+sqrt(dt)*vel*h[5]*clk[l,s]
            pm=g[l]*(p[l]-sign*AMP*dt*half*v[l])+b[l]*xi[l,s]
            old=q[l];q[l]=cos(a)*old+sin(a)*pm
            p[l]=cos(a)*pm-sin(a)*old
    for l in range(2):
        out[2*l]=sqrt(.5*(q[l]**2+p[l]**2))
        z=atan2(-p[l],q[l])-phase[l]
        out[2*l+1]=phase[l]+atan2(sin(z),cos(z))

@njit
def _forward(owner,slots,obs,phase,resp,m,eps,mean,scale,mu,V,Q,A,d,xi,clk,eta,x0,plant,dynamic,signs=None):
    n=len(owner);K=obs.shape[1]
    E=np.empty(n);logadj=np.empty(n);errs=np.zeros(n)
    x=np.empty(4);y=np.empty(4);actual=np.empty(4)
    H=np.empty(4);U=np.empty(4)
    e=np.empty(4);a=np.empty(4);b=np.empty(4);z=np.empty(4)
    alpha=np.empty(4);beta=np.empty(4);val=np.empty(2)
    for p in range(n):
        i=owner[p];h=slots[p]
        for j in range(4):x[j]=x0[p,j]
        adj=0.;energy=0.
        for k in range(K):
            if not plant:
                _innov(resp,i,k,h,xi[p,k],clk[p,k],H,U)
                for j in range(4):
                    e[j]=scale[p,k,j]*eta[p,k,0,j]
                    if k+1<K:
                        v=0.
                        for l in range(j+1):v+=V[p,k+1,j,l]*eta[p,k,1,l]
                        b[j]=d[p,k,j]-(U[j]-e[j]+v)
                    else:b[j]=0.
                # The two independent Gaussian constraints are the
                # future-minus-readout contrast and its regression residual.
                for j in range(4):
                    r=obs[i,k,j]-x[j]-mean[p,k,0,j]-H[j]-e[j]
                    if k+1<K:
                        for l in range(4):r-=A[p,k,j,l]*b[l]
                    a[j]=r
                _solve(V[p,k],a,alpha)
                if k+1<K:
                    _solve(Q[p,k],b,beta)
                    for j in range(4):
                        for l in range(4):beta[j]-=A[p,k,l,j]*alpha[l]
                else:
                    for j in range(4):beta[j]=0.
                for j in range(4):e[j]+=scale[p,k,j]**2*(alpha[j]-beta[j])
                for s in range(S):
                    for l in range(2):
                        u=v=0.
                        for j in range(2*l,2*l+2):
                            u+=resp[i,k,0,0,j,s]*alpha[j]+resp[i,k,0,1,j,s]*beta[j]
                            v+=resp[i,k,1,0,j,s]*alpha[j]+resp[i,k,1,1,j,s]*beta[j]
                        xi[p,k,l,s]+=sqrt(h[l]*h[2+l])*u
                        val[l]=h[5]*v
                    if h[6]>.5:
                        clk[p,k,0,s]+=val[0]+val[1]
                        clk[p,k,1,s]=clk[p,k,0,s]
                    else:
                        for l in range(2):clk[p,k,l,s]+=val[l]
            _innov(resp,i,k,h,xi[p,k],clk[p,k],H,U)
            for j in range(4):
                r=obs[i,k,j]-x[j]-mean[p,k,0,j]-H[j]
                energy+=(r/scale[p,k,j])**2
                if not plant:errs[p]=max(errs[p],abs(r-e[j])/scale[p,k,j])
                y[j]=x[j]+mean[p,k,0,j]+mean[p,k,1,j]+H[j]+U[j]
            if k+1<K:
                if dynamic:
                    if signs is None:
                        _advance(x,h,xi[p,k],clk[p,k],m,eps,phase[i,k+1],actual)
                    else:
                        _coupled(x,h,xi[p,k],clk[p,k],m,eps,phase[i,k+1],actual,signs[p],k==0)
                    for j in range(4):
                        a[j]=actual[j]-mu[p,k+1,j]
                        b[j]=y[j]-mu[p,k+1,j]
                        x[j]=actual[j]
                    adj+=_half_norm(V[p,k+1],b,z)-_half_norm(V[p,k+1],a,z)
                else:
                    for j in range(4):x[j]=y[j]
        E[p]=energy;logadj[p]=adj
    return E,logadj,errs

def bridge(state,owner,rng,*,pool=1,truth=None,dynamic=True,truncate=True):
    n=len(owner);p=state['p'];K=p['obs'].shape[1]
    slots,logZ=chart.discrete(state,owner,rng,pool,None if truth is None else truth['slots'])
    b=_backends(owner,slots,p['obs'],p['r'],*state['G'],state['eps'])
    phase=p['phase'][owner,0]
    x0,wt=initial(phase,b[3][:,0],b[4][:,0],rng,None if truth is None else truth['x'],truncate)
    eta=np.empty((n,K,2,4))
    if truth is None:
        xi=rng.standard_normal((n,K,2,S));clk=rng.standard_normal(xi.shape)
        shared=slots[:,6]>.5
        clk[shared,:,1]=clk[shared,:,0]
        eta[:]=rng.standard_normal(eta.shape)
    else:xi=truth['xi'];clk=truth['clk']
    e,l,err=_forward(owner,slots,p['obs'],p['phase'],state['U'],state['m'],state['eps'],
                     *b[1:],xi,clk,eta,x0,truth is not None,dynamic)
    if not np.isfinite([e,l,err]).all() or np.max(err)>1.e-7:
        raise ArithmeticError('Invalid sequential bridge.')
    rad=x0[:,::2];angle=x0[:,1::2]
    valid=((rad>=INNER)&(rad<=OUTER)&(abs(angle-phase)<=pi)).all(1)
    if truth is not None and not valid.all():raise ArithmeticError('Invalid planted initial point.')
    x=rad*np.exp(1j*angle)if truth is None else truth['x']
    logbase=np.full(n,-np.inf)
    z=logZ+.5*e+l+wt
    logbase[valid]=z[valid]+np.log(rad[valid]).sum(1)
    return dict(slots=slots,xi=xi,clk=clk,x=x,valid=valid,logbase=logbase,
                bridge_error=err,energy=e,logZ=logZ,guide=l,truncation=wt)
