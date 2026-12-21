"""Full-support proposal on static nuisances and all latent innovations.

For fixed Y, freeze a local polar linearization. The proposal distribution
is a *normalized* Gaussian bridge with a flat, unwrapped polar intercept.
Changing the linearization affects efficiency only; importance weights
restore the exact discrete physical law.
"""
from common import np
from period_core import njit,S
from math import sin,cos,sqrt,log
from scipy.special import softmax,logsumexp
import ends_geo_model as model
import ends_geo_quadrature as quad
from ends_audit_direct import INNER,OUTER,LO,HI
from mixture_limit import spectrum,D0
from posterior_gate import AMP
from period_shift import mask

@njit
def _responses(r,phase,carrier,m,eps):
    n,K=r.shape[:2]
    # H and U responses before multiplication by sqrt(D) or v.
    out=np.empty((n,K,2,2,4,S))
    for i in range(n):
        for k in range(K):
            for a in range(2):
                rho=r[i,k,a];ang=phase[i,k,a]
                e=complex(cos(ang),sin(ang))
                speed=1. if a==0 else float(m)
                for s in range(S):
                    for source in range(2):
                        if source==0:
                            h=carrier[0,a,s]*e.conjugate()
                            b=carrier[1,a,s]*e.conjugate()
                        else:
                            h=speed*rho*(e.real*carrier[2,a,s]+e.imag*carrier[3,a,s])*e.conjugate()
                            b=1j*speed*rho/sqrt(S)
                        out[i,k,source,0,2*a,s]=sqrt(eps)*h.real
                        out[i,k,source,0,2*a+1,s]=sqrt(eps)*h.imag/rho
                        out[i,k,source,1,2*a,s]=sqrt(eps)*(b-h).real
                        out[i,k,source,1,2*a+1,s]=sqrt(eps)*(b-h).imag/rho
    return out

def prepare(y,m,tau,bins=24,floor=.02):
    if bins<2 or not 0.<floor<=1.:raise ValueError('Bad sensor histogram.')
    n,K,_=y.shape
    p=model.chart(y,m,tau)
    eps=tau/K
    G=model.geometry(p,m,tau)
    U=_responses(p['r'],p['phase'],model.carrier(m),m,eps)
    x=np.log(LO)+(np.arange(bins)+.5)*np.log(HI/LO)/bins
    D=np.full((n,2,1),D0);g=np.full_like(D,.1375)
    shift=quad._change(p,m,tau,AMP)
    noise=np.broadcast_to(np.exp(2.*x),(*D.shape,bins))
    q=quad._logq(p['z'],p['w'],tau*np.sqrt(K)*spectrum(K)[1],shift,
                  np.clip(p['average'],.2,1.7),noise,D,g,m,.8,1.)[:,:,0]
    prob=(1.-floor)*softmax(q+x,axis=-1)+floor/bins
    return dict(y=y,m=m,tau=tau,p=p,G=G,U=U,hist=prob,eps=eps)

def static(d):
    return np.column_stack([d[2],d[3],d[4][:,1],d[5][:,0],mask(d),d[6]])

def _draw(hist,rng):
    n=len(hist)
    bins=hist.shape[-1]
    a=rng.uniform(size=(n,9))
    a[:,:2]=.18+(.75-.18)*a[:,:2]
    a[:,2:4]=.055+(.22-.055)*a[:,2:4]
    a[:,4]=-1.3+2.6*a[:,4]
    a[:,5]=.5+1.25*a[:,5]
    a[:,6]=a[:,6]<.5
    idx=(hist.cumsum(2)<rng.random((n,2,1))).sum(2).clip(0,bins-1)
    a[:,7:]=LO*np.exp(np.log(HI/LO)*(idx+a[:,7:])/bins)
    return a

def _prior_over_proposal(hist,sig):
    """Continuous standard-deviation prior vs uniform *log-sigma* in a bin."""
    bins=hist.shape[-1]
    h=np.log(HI/LO)/bins
    idx=np.floor(np.log(sig/LO)/h).astype(int).clip(0,bins-1)
    q=np.take_along_axis(hist,idx[:,:,None],axis=2)[:,:,0]
    return np.log(sig*h/((HI-LO)*q)).sum(1)

@njit
def _system(i,h,r,mom,drv,moves,eps,C,mean,scale):
    K=C.shape[0]
    for k in range(K):
        for a in range(4):
            l=a//2
            rho=r[i,k,l];gam=h[2+l];D=h[l]*gam
            speed=h[5]**2;sig=h[7+l]
            kappa=sig if a%2==0 else sig/rho
            scale[k,a]=kappa
            H=gam*drv[i,k,a,0]+D*drv[i,k,a,1]+speed*drv[i,k,a,2]
            H+=sig*sig*drv[i,k,a,3]+h[4]*moves[i,k,2,a]
            B=eps*(-gam*rho+.5*D/rho)if a%2==0 else 0.
            B+=h[4]*moves[i,k,3,a]
            mean[k,0,a]=H;mean[k,1,a]=B-H
            for b in range(4):
                for t in range(3):
                    z=D*mom[i,k,t,a,b,0]
                    if h[6]>.5 or l==b//2:z+=speed*mom[i,k,t,a,b,1]
                    if a==b:z+=(-1. if t==2 else 1.)*kappa**2
                    C[k,t,a,b]=z

@njit
def _factor(C,u,sol,L,solve):
    # If solve=False, return only the log density. If solve=True, also
    # fill Q^{-1}u for a Gaussian conditioning update.
    K=len(u);ell=0.
    for t in range(K):
        if t:
            for j in range(4):
                for l in range(4):
                    z=C[t,2,j,l]
                    for b in range(l):z-=L[t,1,j,b]*L[t-1,0,l,b]
                    L[t,1,j,l]=z/L[t-1,0,l,l]
        for j in range(4):
            for l in range(j+1):
                z=C[t,1,j,l]+C[t+1,0,j,l]
                if t:
                    for b in range(4):z-=L[t,1,j,b]*L[t,1,l,b]
                for b in range(l):z-=L[t,0,j,b]*L[t,0,l,b]
                if j==l:
                    if not z>0.:raise ArithmeticError('Nonpositive proposal covariance.')
                    L[t,0,j,j]=sqrt(z);ell+=log(z)
                else:L[t,0,j,l]=z/L[t,0,l,l]
            x=u[t,j]
            if t:
                for b in range(4):x-=L[t,1,j,b]*sol[t-1,b]
            for l in range(j):x-=L[t,0,j,l]*sol[t,l]
            sol[t,j]=x/L[t,0,j,j]
            ell+=sol[t,j]**2
    if solve:
        for t in range(K-1,-1,-1):
            for j in range(3,-1,-1):
                x=sol[t,j]
                if t+1<K:
                    for b in range(4):x-=L[t+1,1,b,j]*sol[t+1,b]
                for l in range(j+1,4):x-=L[t,0,l,j]*sol[t,l]
                sol[t,j]=x/L[t,0,j,j]
    return -.5*ell

@njit
def _statics(owner,slots,obs,r,mom,drv,moves,eps):
    n=len(owner);K=obs.shape[1]
    out=np.empty(n)
    C=np.empty((K,3,4,4));mean=np.empty((K,2,4));scale=np.empty((K,4))
    rhs=np.empty((K-1,4));sol=np.empty_like(rhs);L=np.empty((K-1,2,4,4))
    for a in range(n):
        i=owner[a]
        _system(i,slots[a],r,mom,drv,moves,eps,C,mean,scale)
        for t in range(K-1):
            for j in range(4):
                rhs[t,j]=obs[i,t+1,j]-obs[i,t,j]-mean[t,1,j]-mean[t+1,0,j]
        out[a]=_factor(C,rhs,sol,L,False)
    return out

def discrete(state,owner,rng,pool=1,truth=None):
    """Multiple-try static row with all other rows kept as auxiliaries."""
    if pool<1:raise ValueError('Need at least one static proposal.')
    n=len(owner)
    ids=np.repeat(owner,pool)
    hist=state['hist'][ids]
    a=_draw(hist,rng)
    if truth is not None:
        if truth.shape!=(n,9):raise ValueError('Bad planted statics.')
        a[::pool]=truth
    p=state['p']
    x=_statics(ids,a,p['obs'],p['r'],*state['G'],state['eps'])
    x+=_prior_over_proposal(hist,a[:,7:])
    if not np.isfinite(x).all():raise ArithmeticError('Nonfinite static proposal.')
    vals=x.reshape(n,pool)
    if truth is None:
        cdf=softmax(vals,axis=1).cumsum(1)
        idx=(cdf<rng.random((n,1))).sum(1).clip(0,pool-1)
    else:
        # Since all subsequent operations are permutation invariant, the
        # planted static row can always occupy the first position.
        idx=np.zeros(n,dtype=int)
    return a[np.arange(n)*pool+idx],logsumexp(vals,axis=1)-log(pool)

@njit
def _path(i,h,resp,mean,xi,clk,f):
    # f[0] is the observed-period increment H. f[1] is the endpoint minus H.
    for k in range(len(xi)):
        for j in range(4):
            l=j//2
            d=sqrt(h[l]*h[l+2])
            for b in range(2):
                x=y=0.
                for t in range(S):
                    x+=resp[i,k,0,b,j,t]*xi[k,l,t]
                    y+=resp[i,k,1,b,j,t]*clk[k,l,t]
                f[k,b,j]=mean[k,b,j]+d*x+h[5]*y

@njit
def _condition(owner,slots,obs,r,mom,drv,moves,eps,resp,xi,clk,eta,x0,plant):
    n=len(owner);K=obs.shape[1]
    C=np.empty((K,3,4,4));mean=np.empty((K,2,4));scale=np.empty((K,4))
    rhs=np.empty((K-1,4));sol=np.empty_like(rhs);L=np.empty((K-1,2,4,4))
    f=np.empty_like(mean)
    state=np.empty(4);push=np.empty(2)
    energy=np.empty(n);check=np.zeros(n)
    for a in range(n):
        i=owner[a];h=slots[a]
        shared=h[6]>.5
        _system(i,h,r,mom,drv,moves,eps,C,mean,scale)
        _path(i,h,resp,mean,xi[a],clk[a],f)
        if not plant:
            for k in range(K-1):
                for j in range(4):
                    rhs[k,j]=obs[i,k+1,j]-obs[i,k,j]-f[k+1,0,j]-f[k,1,j]
                    rhs[k,j]+=scale[k,j]*eta[a,k,j]-scale[k+1,j]*eta[a,k+1,j]
            _factor(C,rhs,sol,L,True)
            for k in range(K):
                for j in range(4):
                    b=sol[k-1,j] if k else 0.
                    c=sol[k,j] if k<K-1 else 0.
                    eta[a,k,j]+=scale[k,j]*(b-c)
                for s in range(S):
                    for l in range(2):
                        u=v=0.
                        for j in range(2*l,2*l+2):
                            if k:
                                u+=resp[i,k,0,0,j,s]*sol[k-1,j]
                                v+=resp[i,k,1,0,j,s]*sol[k-1,j]
                            if k<K-1:
                                u+=resp[i,k,0,1,j,s]*sol[k,j]
                                v+=resp[i,k,1,1,j,s]*sol[k,j]
                        xi[a,k,l,s]+=sqrt(h[l]*h[l+2])*u
                        push[l]=h[5]*v
                    if shared:
                        clk[a,k,0,s]+=push[0]+push[1]
                        clk[a,k,1,s]=clk[a,k,0,s]
                    else:
                        for l in range(2):clk[a,k,l,s]+=push[l]
            _path(i,h,resp,mean,xi[a],clk[a],f)
            for j in range(4):
                x0[a,j]=obs[i,0,j]-f[0,0,j]-scale[0,j]*eta[a,0,j]
        for j in range(4):state[j]=x0[a,j]
        val=0.
        for k in range(K):
            for j in range(4):
                e=(obs[i,k,j]-state[j]-f[k,0,j])/scale[k,j]
                val+=e*e
                if not plant:check[a]=max(check[a],abs(e-eta[a,k,j]))
                state[j]+=f[k,0,j]+f[k,1,j]
        energy[a]=val
    return energy,check

def planted(d,b):
    """Recover midpoint coordinates from the actual anchor supplied by bundle."""
    x=(d[0]-1j*d[1])/np.sqrt(2.)
    t=(b['s']*AMP)[:,None,None,None]
    return dict(x=x,slots=static(d),xi=d[7]+t*b['heat'],clk=d[8]+t*b['clk'])

def bridge(state,owner,rng,*,pool=1,truth=None):
    n=len(owner);p=state['p'];K=p['obs'].shape[1]
    slots,logZ=discrete(state,owner,rng,pool,None if truth is None else truth['slots'])
    eta=np.empty((n,K,4))
    x0=np.empty((n,4))
    phase=p['phase'][owner,0]
    if truth is None:
        xi=rng.standard_normal((n,K,2,S));clk=rng.standard_normal(xi.shape)
        shared=slots[:,6]>.5
        clk[shared,:,1]=clk[shared,:,0]
        eta[:]=rng.standard_normal(eta.shape)
    else:
        xi=truth['xi'];clk=truth['clk'];x=truth['x']
        x0[:,::2]=abs(x)
        x0[:,1::2]=phase+np.angle(x*np.exp(-1j*phase))
    energy,check=_condition(owner,slots,p['obs'],p['r'],*state['G'],state['eps'],state['U'],
                            xi,clk,eta,x0,truth is not None)
    if not np.isfinite(energy).all() or np.max(check)>1.e-7:
        raise ArithmeticError('Failed Gaussian bridge reconstruction.')
    rad=x0[:,::2];angle=x0[:,1::2]
    valid=((rad>=INNER)&(rad<=OUTER)&(abs(angle-phase)<=np.pi)).all(1)
    if truth is not None and not valid.all():raise ArithmeticError('Invalid planted initial point.')
    x=rad*np.exp(1j*angle)
    if truth is not None:
        if np.max(abs(x-truth['x']))>1.e-10:raise ArithmeticError('Invalid angle lifting.')
        x=truth['x']
    # The product of inverse pilot radii and the common annular normalizer
    # cancel across candidates for the same observed record.
    logbase=np.full(n,-np.inf)
    logbase[valid]=logZ[valid]+.5*energy[valid]+np.log(rad[valid]).sum(1)
    return dict(slots=slots,xi=xi,clk=clk,x=x,valid=valid,logbase=logbase,
                bridge_error=check,energy=energy,logZ=logZ)
