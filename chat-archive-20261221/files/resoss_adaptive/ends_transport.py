"""Finite two-point change of variables using the resonant phase and the hidden initial intercept.

There are no time integrals or score approximations in the likelihood ratio.
The approximate averaging law selects an invertible coupling of latent simulations.
"""
from common import *
import origin as ori
from period_core import draws,quadrature,S,njit
from period_bounded import simulate,derivatives
from period_shift import mask
from posterior_gate import AMP
from math import sqrt,cos,sin,pi
LO,HI=ori.LO,ori.HI
def part(d,sel):
    return tuple(x[sel]for x in d)
def prep(data,m,tau,mode='free',width=1.):
    if mode not in ('free','none','fixed','half','center','thermal','clock','reversed','intercept'):
        raise KeyError(mode)
    if not(np.isfinite(width) and width>0.):raise ValueError('Positive boundary width required.')
    v='free'if mode in ('thermal','clock','center','reversed','intercept')else mode
    z=ori.fields(data,m,tau,v,width)
    x=(data[0]-1j*data[1])/np.sqrt(2.)
    r=abs(x)
    n,K=data[7].shape[:2]
    sig=data[6]
    rate=data[2]*data[3]/sig**2
    eps=tau/K
    # Angular velocity in polar coordinates and the radial flux.
    unit=x/r
    phase=unit[:,1]*unit[:,0].conj()**m
    anchor=ori.anchor(rate,sig,K,eps)[:,0]
    inverse=np.sqrt(anchor)/width
    vec=2.**(-.5*(m+1))*np.column_stack([m*r[:,0]**(m-1)*r[:,1],r[:,0]**m])
    a=rate
    if mode in ('free','thermal','clock','intercept'):
        f=.5*eps+ori.green(a,K,eps)[:,1]
        p=r*data[5]/sig
        cov=(p[:,:,None]*p[:,None,:])*(np.eye(2)[None]+mask(data)[:,None,None]*(1.-np.eye(2)))
        cov[:,np.arange(2),np.arange(2)]+=a
        ev,U=np.linalg.eigh(cov)
        u=np.einsum('nij,ni->nj',U,vec/sig)
        g=np.einsum('nij,nj->ni',U,ori.green(ev,K,eps)[:,1]*u)
        angular=(.5*eps*vec+sig*g)/r
    elif mode in ('half','center'):
        f=np.full_like(r,.5*tau)
        angular=f*vec/r
    else:
        f=np.zeros_like(r)
        angular=np.zeros_like(r)
    if mode=='intercept':z['g'][:]=0.
    if mode=='reversed':z['g']*=-1.
    return dict(x=x,r=r,phase=phase,f=f,angular=angular,inverse=inverse,unit=unit,
                g=z['g'],m=m,tau=tau,v=z['v'],div=z['div'],mode=mode)

def coordinate(r,power,C,inverse):
    """Map a single radius, including its polar volume. Endpoints are fixed.

    Increase the tapered logit by C*r^power. C cannot depend on the
    moving radius here. The power derivative must keep the map monotone.
    """
    if power:
        limit=.7/(power*HI**(power-1))
        C=np.clip(C,-limit,limit)
    cap=8./(inverse*HI**power)
    C=np.clip(C,-cap,cap)
    a=np.exp(-(r-LO)*inverse)
    b=np.exp(-(HI-r)*inverse)
    den=1.-a*b
    k=C*r**power*inverse*den/(1.+a*b)
    E=(1.-a)/den*np.expm1(k)
    l=np.log1p(E)
    u=np.log1p(b*E)
    dr=(l-u)/inverse
    moved=r+dr
    jac=k-l-u+np.log1p(dr/r)
    if power:
        w=(1.-a)*(1.-b)/(1.+a*b)
        jac+=np.log1p(C*power*r**(power-1)*w)
    return moved,jac

def initial(field,t):
    """Angular shear followed by two monotone radial updates. Return x_t and log J_t."""
    n=len(field['x']);m=field['m']
    t=np.broadcast_to(t,(n,))
    g=field['angular']
    q=g[:,1]-m*g[:,0]
    b=t/np.maximum(1.,np.abs(t*q)/.7)
    z=field['phase']
    J=np.log1p(b*q*z.imag)
    ang=-b*z.real
    unit=field['unit']*np.exp(1j*ang[:,None]*g)
    psi=(unit[:,1]*unit[:,0].conj()**m).imag
    s=t*psi*2.**(-.5*(m+1))
    init=field['r']
    f=field['f']
    inv=field['inverse']
    r1,j1=coordinate(init[:,0],m-1,s*m*init[:,1]*f[:,0],inv[:,0])
    r2,j2=coordinate(init[:,1],0,-s*r1**m*f[:,1],inv[:,1])
    r=np.column_stack([r1,r2])
    if r.min()<LO-1.e-10 or r.max()>HI+1.e-10:raise ArithmeticError('Escaped prior support')
    return r*unit,J+j1+j2

def process(data,field):
    x=field['x'];g=field['g']
    K=g.shape[1]
    h=field['tau']/(K*S)
    P=ori.carriers(field['m'])
    H=(np.sqrt(2.*h*data[2]*data[3])[:,None,:,None]*(g.conj()[...,None]*P[None,None]).real)
    v=np.sqrt(h)*data[5][:,None,:]*(x[:,None,:].conj()*g).imag
    shared=mask(data)
    v[shared]=v[shared].sum(-1,keepdims=True)
    if field['mode']=='thermal':v*=0.
    if field['mode']=='clock':H*=0.
    dot=np.sum(data[7]*H,axis=(1,2,3))
    norm=np.sum(H**2,axis=(1,2,3))
    a=v.copy()
    a[shared,:,1]=0.
    dot+=np.einsum('nklj,nkl->n',data[8],a)
    norm+=S*np.sum(a*a,axis=(1,2))
    return H,v,dot,norm

def forward(d,m,t,tau,x,heat,clk):
    q,p=np.sqrt(2.)*x.real,-np.sqrt(2.)*x.imag
    args=(q,p)+d[2:7]+(heat,clk,d[9])
    return simulate(args,m,t,tau)[0]

def couple(d,m,tau,rng,amp=AMP,mode='free',width=1.,details=False):
    """sample an observation, a positive weight M and a bounded exact posterior sign label"""
    if amp<=0. or tau<=0. or m not in (1,2,3):raise ValueError('bad experiment')
    a=prep(d,m,tau,mode,width)
    xp,jp=initial(a,amp)
    xn,jn=initial(a,-amp)
    M=.5*(np.exp(jp)+np.exp(jn))
    p=np.exp(jp)/(2.*M)
    s=np.where(rng.random(len(p))<p,1.,-1.)
    t=s*amp
    u,v,z,e=process(d,a)
    sel=s[:,None]>0.
    x=np.where(sel,xp,xn)
    xa=np.where(sel,xn,xp)
    offset=2.*t[:,None,None,None]
    y=forward(d,m,t,tau,x,d[7],d[8])
    yalt=forward(d,m,-t,tau,xa,d[7]+offset*u,d[8]+offset*v[...,None])
    noise=d[9][...,0]+1j*d[9][...,1]
    diff=(y-yalt)*s[:,None,None]/d[6][:,None,:]
    h0=.5*(jp-jn)
    h1=amp*(z+t*e)
    h2=.5*np.sum((noise.conj()*diff).real,axis=(1,2))+.25*s*np.sum(abs(diff)**2,axis=(1,2))
    label=np.tanh(h0+h1+h2)
    if not np.isfinite([M,label]).all()or np.min(M)<=0.:raise ArithmeticError('bad likelihood')
    if details:return dict(y=y,other=yalt,M=M,label=label,s=s,p=p,x=x,xa=xa,
                     term=np.column_stack([h0,h1,h2]),norm=e,delta=diff,initial=a)
    return y,M,label
