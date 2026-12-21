"""One exact finite-state conditional control using a frozen Gaussian proposal.

Only the training simulator supplies sigma. The true prior on all remaining
physical parameters is kept continuous through an exchangeable finite pool.
The proposal is integrated exactly over this *augmented* state, not used as
an importance estimate of the true mean. Every record starts in stationarity.
"""
from common import np
import mixture_limit as model
from period_core import S,njit
from period_shift import mask
from scipy.fft import idct
from scipy.special import softmax
from math import sqrt,cos,pi,sin
from functools import lru_cache
from period_bounded import derivatives
from period_core import quadrature

@lru_cache(None)
def impulse(m):
    w=2*np.pi*np.arange(S)[None,:]*np.array([1.,m])[:,None]/S
    # Real/imaginary rows are orthonormal in the nominal thermal innovations.
    return -1j*np.sqrt(2./S)*np.exp(-1j*w)

def pool_data(data,m,pool,rng,paired):
    n=len(data[0]);B=mask(data)
    if pool<1 or (paired and pool%2):raise ValueError('Use a positive pool, even when paired.')
    h=pool//2 if paired else pool
    a=rng.random((n,h,7))
    a[:,:,:2]=.18+.57*a[:,:,:2]
    a[:,:,2:4]=.055+.165*a[:,:,2:4]
    a[:,:,4]=-1.3+2.6*a[:,:,4]
    a[:,:,5]=.5+1.25*a[:,:,5]
    a[:,:,6]=a[:,:,6]>.5
    a[:,0,:2]=data[2];a[:,0,2:4]=data[3]
    a[:,0,4]=data[4][:,1];a[:,0,5]=data[5][:,0];a[:,0,6]=B
    # By exchangeability the true index can be stored in the first column.
    # Every continuous candidate is drawn from the original nuisance prior.
    if paired:
        b=a.copy()
        b[:,:,6]=1.-a[:,:,6]
        a=np.concatenate([a,b],axis=1)
    nodes=np.empty((n,pool,4))
    nodes[:,:,:2]=a[:,:,:2]*a[:,:,2:4]
    nodes[:,:,2]=a[:,:,5]**2
    nodes[:,:,3]=a[:,:,6]
    return a,nodes

def projected(xi,clock,m,tau,x,row):
    # Return the projected endpoint paths without x0 or the sensor.
    scale=np.sqrt(tau/xi.shape[1])
    v=np.sqrt(row[:,:2]*row[:,2:4])[:,None,:]
    z=np.einsum('nkij,ij->nki',xi,impulse(m))*v
    speed=1j*x*row[:,5:6]*np.array([[1.,m]])
    z+=speed[:,None,:]*(clock.sum(-1)/np.sqrt(S))
    return scale*np.cumsum(z,axis=1)

def solve_modes(z,w,r,sig,row,unit):
    # Apply the inverse block covariance in the physical complex frame.
    heat=row[:,:2]*row[:,2:4]
    R=z*unit[:,None,:].conj()
    diag=sig[:,None,:]**2+heat[:,None,:]*w[None,:,None]
    radial=R.real/diag
    rhs=R.imag
    h=r*row[:,5:6]
    d1=diag[:,:,0];d2=diag[:,:,1]
    a=w*h[:,0,None]**2;b=w*h[:,1,None]**2
    u=w*(h[:,0]*h[:,1]*row[:,6])[:,None]
    det=d1*d2+d1*b+d2*a+a*b*(1.-row[:,6,None])
    t=np.empty_like(rhs)
    t[:,:,0]=((d2+b)*rhs[:,:,0]-u*rhs[:,:,1])/det
    t[:,:,1]=((d1+a)*rhs[:,:,1]-u*rhs[:,:,0])/det
    return (radial+1j*t)*unit[:,None,:]

def correct(y,m,tau,sig,row,xi,clock,eta,z0,x=None):
    # Matheron's rule in the *centered* observation coordinate, followed by
    # the exact flat-intercept conditional. The shared clock is updated once.
    if x is None:x=model.position(y)
    n,K=y.shape[:2]
    both=row[:,6]>.5
    w,d,b,unit,r,R=model.physical_weights(m,tau,K,x,True)
    q=projected(xi,clock,m,tau,x,row)
    residual=model.dct_columns(y-q-sig[:,None,:]*eta)
    h=solve_modes(residual,w,r,sig,row,unit)
    p=np.zeros_like(y)
    p[:,1:]=h
    a=idct(p,type=2,norm='ortho',axis=1,workers=1)
    g=np.sqrt(tau/K)*np.cumsum(a[:,::-1],axis=1)[:,::-1]
    amp=np.sqrt(row[:,:2]*row[:,2:4])
    P=impulse(m)
    heat=amp[:,None,:]*g
    xi=xi+heat.real[:,:,:,None]*P.real+heat.imag[:,:,:,None]*P.imag
    direction=1j*x*row[:,5:6]*np.array([[1.,m]])
    ct=(direction[:,None,:].conj()*g).real
    ct[both]=ct[both].sum(-1,keepdims=True)
    clock=clock+ct[:,:,:,None]/np.sqrt(S)
    path=projected(xi,clock,m,tau,x,row)
    xnew=(y-path).mean(1)+z0*(sig/np.sqrt(K))
    return xnew,xi,clock,path

@njit
def _forward(x0,row,xi,clk,m,tau,theta,coef):
    # The single extra microstep replay does not retain a full trajectory.
    n,K=xi.shape[:2]
    y=np.zeros((n,K,2),np.complex128)
    h=tau/(K*S)
    x=np.empty(2);p=np.empty(2);a=np.empty(2);b=np.empty(2)
    om=np.empty(2);v=np.empty(2)
    for i in range(n):
        for l in range(2):
            x[l]=sqrt(2.)*x0[i,l].real
            p[l]=-sqrt(2.)*x0[i,l].imag
            a[l]=np.exp(-2.*h*row[i,2+l])
            b[l]=sqrt(row[i,l]*(1.-a[l]**2))
            om[l]=2*pi*(1 if l==0 else m)/S+h*(0. if l==0 else row[i,4])
            v[l]=sqrt(h)*row[i,5]*(1 if l==0 else m)
        for k in range(K):
            for j in range(S):
                f=derivatives(x[0],x[1],m)
                step=h*(.5 if k==0 and j==0 else 1.)
                for l in range(2):
                    y[i,k,l]+=complex(coef[l,0,j],coef[l,1,j])*x[l]
                    ang=om[l]+v[l]*clk[i,k,l,j]
                    c=cos(ang);s=sin(ang)
                    pm=a[l]*(p[l]-theta[i]*step*f[l])+b[l]*xi[i,k,l,j]
                    x[l],p[l]=c*x[l]+s*pm,c*pm-s*x[l]
    return y

def proposal(data,y,m,theta,seed,tau,pool=32,paired=True,details=False):
    n,K=y.shape[:2]
    if pool==1:paired=False
    sig=data[6]
    if not (n>0 and K>=2 and np.all(sig>0) and tau>0. and m in (1,2,3)):
        raise ValueError('Invalid physical inputs.')
    x0=(data[0]-1j*data[1])/np.sqrt(2.)
    if np.min(abs(x0)**2)<.45-1.e-11 or np.max(abs(x0)**2)>1.85+1.e-11:
        raise ValueError('Need the original annular initial prior.')
    t=np.asarray(np.broadcast_to(theta,(n,)),dtype=float).copy()
    rng=np.random.default_rng(seed)
    x=model.position(y)
    z,w,d,b,r,R=model.frame(y,m,tau,x,True,False)
    a,nodes=pool_data(data,m,pool,rng,paired)
    vals=model.evidence(z,w,d,R,r,sig**2,nodes)
    weights=softmax(vals[:,:,0],axis=1)
    post_mean=(vals[:,:,1]*weights).sum(1)
    true=vals[:,0,1]
    idx=(rng.random((n,1))>weights.cumsum(1)).sum(1).clip(max=pool-1)
    selected=a[np.arange(n),idx]
    cand=vals[np.arange(n),idx,1]
    xi=rng.standard_normal(data[7].shape)
    clk=rng.standard_normal(data[8].shape)
    both=selected[:,6]>.5
    clk[both,:,1]=clk[both,:,0]
    eta=rng.standard_normal(y.shape)+1j*rng.standard_normal(y.shape)
    z0=rng.standard_normal(x.shape)+1j*rng.standard_normal(x.shape)
    xp,xi,clk,path=correct(y,m,tau,sig,selected,xi,clk,eta,z0,x)
    inside=((abs(xp)**2>=.45)&(abs(xp)**2<=1.85)).all(1)
    yp=_forward(xp,selected,xi,clk,m,tau,t,quadrature(m))
    old=projected(data[7],data[8],m,tau,x,a[:,0,:])
    def energy(v):
        return np.sum(abs(v/sig[:,None,:])**2,axis=(1,2))
    log_current=.5*(energy(y-old-x0[:,None,:])-(data[9]**2).sum((1,2,3)))
    log_proposed=.5*(energy(y-path-xp[:,None,:])-energy(y-yp))
    accept=inside*np.exp(np.minimum(0.,log_proposed-log_current))
    # E[accept*(cand-true) | Y,sigma,pool,theta] = 0 by reversibility.
    # E[post_mean-cand | Y,sigma,pool,theta] = 0 by exact summation.
    naive=b*(post_mean-true)
    delta=naive+b*(1.-accept)*(true-cand)
    if not np.isfinite(delta).all():raise ArithmeticError('Nonfinite MH correction.')
    out=dict(delta=delta,naive_delta=naive,accept=accept,outside=~inside,move=idx!=0,
          proposed=b*cand,frozen=b*true,pool_mean=b*post_mean,
          ess=1./np.sum(weights**2,axis=1),shared_prob=np.sum(nodes[:,:,3]*weights,axis=1))
    if details:out.update(idx=idx,candidates=a,nodes=nodes,weights=weights,values=vals,
        current_log_ratio=log_current,proposed_log_ratio=log_proposed,x=x,xp=xp,
        proposed_xi=xi,proposed_clock=clk,yp=yp,projected_current=old,projected_proposed=path)
    return out

def labels(data,m,theta,seed,tau=.72,pool=32,paired=True):
    """Training labels for prior draws at fixed or independently sampled theta.
    The auxiliary seed must be independent of the simulator and parameter.
    mh and origin are unbiased given Y,theta,sigma. naive is only diagnostic.
    """
    import origin_project as op
    y,base=op.labels(data,m,theta,tau)
    out=proposal(data,y,m,theta,seed,tau,pool,paired)
    out.update(origin=base['origin'],mh=base['origin']+out['delta'],
               naive=base['origin']+out['naive_delta'])
    return y,out
