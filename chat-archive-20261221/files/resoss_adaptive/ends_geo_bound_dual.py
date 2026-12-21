"""Balanced endpoint proposals on the same transported latent chart.

Each proposal follows one physical endpoint, then returns to the common
midpoint. Both endpoint proposal densities are evaluated before forming
the likelihood ratio. Sampling the more plausible sign does not bound
away or discard the less plausible one.
"""
from common import np
from math import log,exp,expm1,log1p,sqrt,sin,cos,atan2
from scipy.special import logsumexp,softmax,expit
from period_core import njit,S,quadrature
from posterior_gate import AMP
from ends_audit_direct import INNER,OUTER
import ends_feedback as feedback
import ends_geo_bound_chart as chart
import ends_geo_bound_flow as flow

@njit
def _inverse_radius(y,power,C,inverse):
    if power:
        limit=.7/(power*OUTER**(power-1))
        C=max(-limit,min(limit,C))
    cap=8./(inverse*OUTER**power)
    C=max(-cap,min(cap,C))
    lo=INNER;hi=OUTER
    for it in range(49):
        r=.5*(lo+hi)
        a=exp(-(r-INNER)*inverse)
        b=exp(-(OUTER-r)*inverse)
        den=1.-a*b
        k=C*r**power*inverse*den/(1.+a*b)
        E=(1.-a)/den*expm1(k)
        z=r+(log1p(E)-log1p(b*E))/inverse
        if z<y:lo=r
        else:hi=r
    return .5*(lo+hi)

@njit
def _radii(x,f,inv,m,sign):
    n=len(x);out=np.empty((n,2))
    for i in range(n):
        t=sign[i]*AMP
        p=x[i,0]/abs(x[i,0]);q=x[i,1]/abs(x[i,1])
        s=t*(q*p.conjugate()**m).imag*2.**(-.5*(m+1))
        r2=_inverse_radius(abs(x[i,1]),0,-s*abs(x[i,0])**m*f[i,1],inv[i,1])
        r1=_inverse_radius(abs(x[i,0]),m-1,s*m*r2*f[i,0],inv[i,0])
        out[i,0]=r1;out[i,1]=r2
    return out

@njit
def _angles(x,r,g,m,sign):
    out=np.empty_like(x)
    for i in range(len(x)):
        t=sign[i]*AMP
        h=g[i,1]-m*g[i,0]
        b=t/max(1.,abs(t*h)/.7)
        p=x[i,0]/abs(x[i,0]);q=x[i,1]/abs(x[i,1])
        w=q*p.conjugate()**m
        v=atan2(w.imag,w.real)
        lo=v-.71;hi=v+.71
        for it in range(49):
            z=.5*(lo+hi)
            if z-b*h*cos(z)<v:lo=z
            else:hi=z
        for j in range(2):
            a=b*cos(.5*(lo+hi))*g[i,j]
            out[i,j]=r[i,j]*(x[i,j]/abs(x[i,j]))*complex(cos(a),sin(a))
    return out

def package(x,slots,xi,clk,m):
    n=len(x);K=xi.shape[1]
    det=np.column_stack([np.zeros(n),slots[:,4]])
    speed=slots[:,5,None]*np.array([1.,m])
    return (np.sqrt(2.)*x.real,-np.sqrt(2.)*x.imag,slots[:,:2].copy(),slots[:,2:4].copy(),
            det,speed,slots[:,7:].copy(),xi,clk,np.zeros((n,K,2,2)))

def invert(x,slots,xi,clk,sign,m,tau,mode='free',width=1.):
    # The radial step uses the transformed angle. Undo the second radius
    # first. The angular shear then uses both *original* radii.
    p=feedback.prep(package(x,slots,xi,clk,m),m,tau,mode,width)
    r=_radii(x,p['f'],p['inverse'],m,sign)
    z=r*(x/abs(x))
    u=feedback.prep(package(z,slots,xi,clk,m),m,tau,mode,width)
    return _angles(x,r,u['angular'],m,sign)

def paired(y,slots,x,xi,clk,sign,m,tau,*,mode='free',width=1.,strength=1.,cap=1.,base=None):
    if base is None:base=invert(x,slots,xi,clk,sign,m,tau,mode,width)
    d=package(base,slots,xi,clk,m)
    p=feedback.prep(d,m,tau,mode,width)
    xp,jp=feedback.initial(p,AMP);xn,jn=feedback.initial(p,-AMP)
    chosen=np.where(sign[:,None]>0.,xp,xn)
    other=np.where(sign[:,None]>0.,xn,xp)
    error=np.max(abs(chosen-x))
    if error>1.e-9:raise ArithmeticError('Endpoint initial map inverse failed.')
    a=np.empty_like(xi);b=np.empty_like(clk)
    shared=slots[:,6]>.5
    if not np.array_equal(feedback.mask(d),shared):raise ArithmeticError('Wrong clock dimension.')
    f,g=feedback._both(xp,xn,sign*AMP,*d[2:9],shared,m,tau,AMP,quadrature(m),
           feedback.ori.carriers(m),*feedback.fractions(m,'exact'),float(strength),True,True,True,
           True,a,b,float(cap))
    u=(y[:,:,None,:]-f)/slots[:,None,None,7:]
    energy=np.sum(abs(u)**2,axis=(1,3))
    odd=.5*(jp-jn)+g[:,0]+.25*(energy[:,1]-energy[:,0])
    side=(sign<0.).astype(int)
    row=np.arange(len(side))
    offset=2.*AMP*sign[:,None,None,None]
    return dict(odd=odd,x=other,xi=xi+offset*a,clk=clk+offset*b,
                anchor_energy=energy[row,side],other_energy=energy[row,1-side],error=error)

@njit
def _both_evidence(owner,slots,obs,r,mom,drv,moves,eps):
    n=len(owner);K=obs.shape[1]
    out=np.empty((n,2))
    C=np.empty((K,3,4,4));mean=np.empty((K,2,4));scale=np.empty((K,4))
    rhs=np.empty((K-1,4));sol=np.empty_like(rhs);L=np.empty((K-1,2,4,4))
    for a in range(n):
        i=owner[a]
        chart._system(i,slots[a],r,mom,drv,moves,eps,C,mean,scale)
        for side in range(2):
            s=1.-2.*side
            for t in range(K-1):
                for j in range(4):
                    change=moves[i,t,1,j]-moves[i,t,0,j]+moves[i,t+1,0,j]
                    rhs[t,j]=obs[i,t+1,j]-obs[i,t,j]-mean[t,1,j]-mean[t+1,0,j]-s*change
            out[a,side]=chart._factor(C,rhs,sol,L,False)
    return out

def discrete(state,owner,rng,pool,truth=None):
    n=len(owner)
    ids=np.repeat(owner,pool)
    hist=state['hist'][ids]
    a=chart._draw(hist,rng)
    if truth is not None:a[::pool]=truth['slots']
    p=state['p']
    z=_both_evidence(ids,a,p['obs'],p['r'],*state['G'],state['eps'])
    z+=chart._prior_over_proposal(hist,a[:,7:])[:,None]
    if not np.isfinite(z).all():raise ArithmeticError('Invalid static sign densities.')
    vals=z.reshape(n,pool*2)
    logZ=logsumexp(vals,axis=1)-log(2.*pool)
    if truth is None:
        cdf=softmax(vals,axis=1).cumsum(1)
        idx=(cdf<rng.random((n,1))).sum(1).clip(0,2*pool-1)
        sign=1.-2.*(idx%2)
        selected=a[np.arange(n)*pool+idx//2]
    else:
        # The proposal sign is integrated below, never revealed as a label.
        selected=truth['slots']
        sign=truth['s']
    return selected,sign,logZ

def _endpoint(state,owner,slots,sign,rng,*,x=None,xi=None,clk=None,truncate=True,dynamic=True,recenter=None):
    n=len(owner);p=state['p'];K=p['obs'].shape[1]
    b=flow._backends(owner,slots,p['obs'],p['r'],*state['G'],state['eps'],sign)
    phase=p['phase'][owner,0]
    x0,wt=flow.initial(phase,b[3][:,0],b[4][:,0],rng,x,truncate)
    eta=np.empty((n,K,2,4))
    plant=x is not None
    if not plant:
        xi=rng.standard_normal((n,K,2,S));clk=rng.standard_normal(xi.shape)
        shared=slots[:,6]>.5
        clk[shared,:,1]=clk[shared,:,0]
        eta[:]=rng.standard_normal(eta.shape)
    if isinstance(recenter,tuple):
        if not dynamic:raise ValueError('Tangent proposal requires a dynamic guide.')
        import ends_geo_bound_tangent
        l,err=ends_geo_bound_tangent.run(state,owner,slots,sign,b,xi,clk,x0,plant,*recenter)
        e=np.zeros_like(l)
    elif recenter is None:
        e,l,err=flow._forward(owner,slots,p['obs'],p['phase'],state['U'],state['m'],state['eps'],
                             *b[1:],xi,clk,eta,x0,plant,dynamic,sign)
    else:
        if not dynamic:raise ValueError('Period recentering requires a dynamic guide.')
        import ends_geo_bound_recenter
        l,err=ends_geo_bound_recenter.run(state,owner,slots,sign,b,xi,clk,eta,x0,plant,rate=recenter)
        e=np.zeros_like(l)
    if not np.isfinite([e,l,err]).all()or np.max(err)>1.e-7:
        raise ArithmeticError('Invalid conditional endpoint innovations.')
    rad=x0[:,::2];angle=x0[:,1::2]
    valid=((rad>=INNER)&(rad<=OUTER)&(abs(angle-phase)<=np.pi)).all(1)
    if plant and not valid.all():raise ArithmeticError('Invalid planted endpoint.')
    if not plant:x=rad*np.exp(1j*angle)
    logA=.5*e+l+wt+np.log(np.maximum(rad,1.e-30)).sum(1)
    return dict(x=x,xi=xi,clk=clk,logA=logA,valid=valid,err=err.max(),logZ=b[0])

def sample(state,owner,rng,pool,*,truth=None,dynamic=True,truncate=True,recenter=None,**options):
    slots,sign,Z=discrete(state,owner,rng,pool,truth)
    config=dict(dynamic=dynamic,truncate=truncate,recenter=recenter)
    kwargs={}if truth is None else {k:truth[k]for k in ('x','xi','clk')}
    a=_endpoint(state,owner,slots,sign,rng,**config,**kwargs)
    valid=a['valid']
    base=None if truth is None else truth['base']
    # Invalid prior-support cases retain zero target weight. A placeholder
    # inside support is used only so the inverse map can be vectorized.
    x=np.where(valid[:,None],a['x'],1.+0j)
    paired_state=paired(state['y'][owner],slots,x,a['xi'],a['clk'],sign,
                         state['m'],state['tau'],base=base,**options)
    b=_endpoint(state,owner,slots,-sign,rng,x=paired_state['x'],
                xi=paired_state['xi'],clk=paired_state['clk'],**config)
    odd=paired_state['odd']
    pos=-np.logaddexp(0.,-2.*sign*odd)
    neg=-np.logaddexp(0.,2.*sign*odd)
    la=a['logA']-.5*paired_state['anchor_energy']
    lb=b['logA']-.5*paired_state['other_energy']
    w=Z-np.logaddexp(pos-la,neg-lb)
    w[~valid]=-np.inf
    r=np.where(valid,np.tanh(odd),0.)
    if not np.array_equal(np.isfinite(w),valid) or not np.isfinite(r).all():
        raise ArithmeticError('Nonfinite mixture likelihood ratio.')
    return w,r,max(a['err'],b['err'],paired_state['error'])

def bank(data,m,tau,seed,*,count=8,pool=4,chunk=128,mode='free',strength=1.,cap=1.,
         width=1.,bins=24,floor=.02,truncate=True,dynamic=True,recenter=None):
    if count<1 or pool<1 or chunk<1:raise ValueError('Positive counts required.')
    rng=np.random.default_rng(seed)
    config=dict(mode=mode,strength=strength,cap=cap,width=width)
    b=feedback.bundle(data,m,tau,rng,details=True,**config)
    y,M,r=feedback.draw(b)
    n=len(M);rows=np.arange(n)
    state=chart.prepare(y,m,tau,bins=bins,floor=floor)
    truth=dict(base=b['field']['x'],slots=chart.static(data),s=b['s'],xi=data[7],clk=data[8],
               x=np.where(b['s'][:,None]>0.,b['xp'],b['xn']))
    logw=np.empty((n,count));label=np.empty_like(logw)
    kwargs=dict(pool=pool,truncate=truncate,dynamic=dynamic,recenter=recenter,**config)
    logw[:,0],label[:,0],error=sample(state,rows,rng,truth=truth,**kwargs)
    check=abs(label[:,0]-r)
    if np.max(check)>1.e-7:raise ArithmeticError('Invalid dual-anchor replay.')
    owner=np.repeat(rows,count-1);pos=np.tile(np.arange(1,count),n)
    for start in range(0,len(pos),chunk):
        j=slice(start,start+chunk);ix=owner[j]
        w,t,e=sample(state,ix,rng,**kwargs)
        logw[ix,pos[j]]=w;label[ix,pos[j]]=t
        error=max(error,e)
    return dict(y=y,M=M,logw=logw,label=label,raw=r,replay=check,bridge_error=error,
                anchor_sign=b['s'])
