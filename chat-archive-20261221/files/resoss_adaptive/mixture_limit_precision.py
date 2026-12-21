"""A sensor-only control using the physical measurement residual.

Given the clean trajectory and the measurement, the posterior expectation
of precision has an exact truncated-gamma representation. The coefficient
uses only those conditioning variables and the known nonlinear simulator.
"""
from common import np
from scipy.special import gammainc,gammaincc
from mixture_limit import averaged,position,spectrum
from mixture_limit_mh import solve_modes
from period_shift import mask
from scipy.fft import dct
L=1./.16**2
H=1./.018**2

def expected(errsum,K,order=1):
    # errsum is the squared physical residual in each complex output.
    a=K-.5
    source=np.asarray(errsum,dtype=float)
    r=.5*np.atleast_1d(source)
    if (not np.isfinite(r).all() or np.min(r)<0. or K<2 or order not in (1,2)):
        raise ValueError('Bad precision parameters.')
    # Extremely unlikely tails can round incomplete gamma differences to
    # zero. We cannot replace those terms with a plug-in without bias.
    lo=L*r;hi=H*r
    def val(x):
        return np.where(lo>a,gammaincc(x,lo)-gammaincc(x,hi),gammainc(x,hi)-gammainc(x,lo))
    mass=val(a)
    invalid=(r<=0.)|(mass<1.e-160)
    u=np.where(invalid,1.,r)
    p=np.where(invalid,1.,mass)
    factor=a/u
    if order==2:factor*=(a+1.)/u
    out=factor*(val(a+order)/p)
    invalid|=(out<(L*(1.-1.e-8))**order)|(out>(H*(1.+1.e-8))**order)|~np.isfinite(out)
    if np.any(r==0.):
        out[r==0.]=a/(a+order)*H**order*(1.-(L/H)**(a+order))/(1.-(L/H)**a)
        invalid &= r>0.
    if np.any(invalid):
        import mpmath as mp
        with mp.workdps(80):
            for j in zip(*np.where(invalid)):
                b=mp.mpf(float(r[j]))
                ans=mp.gammainc(a+order,b*L,b*H)/mp.gammainc(a,b*L,b*H)/b**order
                out[j]=float(ans)
    if not np.isfinite(out).all():raise ArithmeticError('Nonfinite conditional moment.')
    return out.reshape(source.shape)

def correction(data,y,m,theta,tau,*,visible=False,details=False):
    n,K=y.shape[:2]
    sig=data[6]
    if not (K>=2 and tau>0 and m in (1,2,3)and np.all(sig>=.018) and np.all(sig<=.16)):
        raise ValueError('Use original simulator parameters.')
    t=np.broadcast_to(theta,(n,))
    # The physical error is observed minus the noiseless simulator signal.
    # It stays fixed when integrating the sensor scale conditionally.
    residual=(data[9]**2).sum((1,3))*(sig**2)
    u=expected(residual,K)
    x=position(y)if visible else(data[0]-1j*data[1])/np.sqrt(2.)
    unit=np.where(abs(x)>0.,x/np.maximum(abs(x),1.e-30),1.+0j)
    row=np.column_stack([data[2],data[3],data[4][:,1],data[5][:,0],mask(data)])
    speed=data[5]
    r=abs(x)*np.array([[1.,m]])
    R=averaged(x,m)
    drift=x*(-data[3]-.5*speed**2+1j*data[4])+t[:,None]*R
    z=dct(y,type=2,norm='ortho',axis=1,workers=1)[:,1:,:]
    a,v=spectrum(K)
    w=K*tau*(a-1./(6.*K*K))
    v=v*(np.sqrt(K)*tau)
    centered=z-v[None,:,None]*drift[:,None,:]
    solve=lambda vec:solve_modes(vec,w,r,1./np.sqrt(u),row,unit)
    X=solve(centered)
    U=solve(R[:,None,:]*v[None,:,None])
    jac=(X.conj()*U).real.sum(1)/(u*u)
    delta=(jac*(u-1./sig**2)).sum(1)
    if not details:return delta
    return dict(delta=delta,precision=u,derivative=jac,X=X,U=U,frozen=(centered*U.conj()).real.sum((1,2)),
                weight=w,aux=row,probe=centered,unit=unit,radii=r,response=R[:,None,:]*v[None,:,None])

def estimate(data,y,m,theta,tau,*,clean=True,details=False):
    # Approximate the susceptibility to precision in an amplitude and slow
    # phase chart. The coefficient does not require the actual latent sigma.
    n,K=y.shape[:2]
    sig=data[6]
    if not (K>=2 and tau>0 and m in (1,2,3)and np.all(sig>=.018) and np.all(sig<=.16)):
        raise ValueError('Use original simulator parameters.')
    t=np.broadcast_to(theta,(n,))
    noise=(data[9][:,:,:,0]+1j*data[9][:,:,:,1])*sig[:,None,:]
    u=expected((abs(noise)**2).sum(1),K)
    # Reconstruct the clean path from the simulator-only physical residual.
    x=y-noise if clean else y
    row=np.column_stack([data[2],data[3],data[4][:,1],data[5][:,0],mask(data)])
    amp=abs(x)
    avg=np.clip(amp.mean(1),.2,2.5)
    radius=np.clip((amp[:,1:]+amp[:,:-1])*.5,.2,2.5)
    angle=np.angle(x[:,:-1])+.5*np.angle(x[:,1:]*x[:,:-1].conj())
    unit=np.exp(1j*angle)
    R=averaged((radius*unit).reshape(-1,2),m).reshape(n,K-1,2)*unit.conj()
    r=avg*np.array([[1.,m]])
    drift=data[3][:,None,:]*(.5*data[2][:,None,:]/radius-radius)+1j*data[4][:,None,:]*radius
    eps=tau/K
    signal=np.diff(abs(y),axis=1)+1j*radius*np.angle(y[:,1:]*y[:,:-1].conj())
    Y=signal-eps*(drift+t[:,None,None]*R)
    def modes(v):
        acc=np.zeros_like(y)
        acc[:,1:]=np.cumsum(v,axis=1)
        return dct(acc,type=2,norm='ortho',axis=1,workers=1)[:,1:,:]
    a,_=spectrum(K)
    w=K*tau*(a-1./(6.*K*K))
    solve=lambda vec:solve_modes(vec,w,r,1./np.sqrt(u),row,np.ones_like(avg))
    X=solve(modes(Y))
    U=solve(modes(eps*R))
    jac=(X.conj()*U).real.sum(1)/(u*u)
    by_channel=jac*(u-1./sig**2)
    delta=by_channel.sum(1)
    if not details:return delta
    return dict(delta=delta,channel=by_channel,precision=u,derivative=jac,
            fluctuation=np.linalg.norm(R-R.mean(1,keepdims=True),axis=1)/np.maximum(1.e-8,np.linalg.norm(R,axis=1)))

def control(data,y,m,theta,tau):
    """Correction for an existing label. No new simulated trajectories.

    The mid-window decorrelation factor is a fixed heuristic using the
    second clock speed, constant under integration of the sensor precision.
    """
    return np.exp(-.25*tau*data[5][:,1]**2)*estimate(data,y,m,theta,tau)

def bounded_control(data,y,m,theta,tau,*,details=False):
    """Asymptotically safe optional version with a cap on the coefficient.

    The threshold uses the simulator's dimensionless coordinates. Clipping
    the realized correction instead would break the conditional identity.
    """
    detail=estimate(data,y,m,theta,tau,details=True)
    K=y.shape[1]
    shrink=np.exp(-.25*tau*data[5][:,1]**2)
    cap=tau*K**.75
    ratio=np.linalg.norm(detail['derivative'],axis=1)*shrink/cap
    factor=1./np.maximum(1.,ratio)
    raw=shrink*detail['delta']
    delta=factor*raw
    if not np.isfinite(delta).all():raise ArithmeticError('Nonfinite truncated correction.')
    if details:return dict(delta=delta,raw=raw,factor=factor,ratio=ratio)
    return delta

def labels(data,m,theta,tau=.72,*,seed=None,pool=16):
    """Training-only. With seed=None the optional block control is skipped.

    Use out['sensor'] for the cheap correction. Passing an independent
    auxiliary seed also supplies out['mh'] and out['combined'].
    """
    import origin_project as op
    y,d=op.labels(data,m,theta,tau)
    v=control(data,y,m,theta,tau)
    out=dict(origin=d['origin'],precision_delta=v,sensor=d['origin']+v)
    if seed is not None:
        from mixture_limit_block import proposal
        aux=proposal(data,y,m,theta,seed,tau,pool=pool)
        out.update(aux)
        out.update(mh=out['origin']+aux['delta'],combined=out['sensor']+aux['delta'])
    return y,out
