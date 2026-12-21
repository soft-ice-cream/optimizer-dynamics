"""A fourth-order instrumental loss for repeated stochastic oscillations.

Queries are exogenous controls. Only the two measured records, paired at
the same settings, enter the moment construction. No latent path is used.
Each row is one independent pair of multichannel complex records.
"""
from rotorx_core import *
from functools import lru_cache
KNOWN=('white','colored','swap','window','mismatch','bounded')
P=4
STEP=2
POWERS=tuple((0,L)for L in range(1,H-STEP))
ORDERS=tuple((a,L)for L in range(1,H-STEP)for a in range(min(L,H-STEP-L)))
NULLS=tuple((a,L)for L in range(1,H)for a in range(1,min(L,H-L)))
def gaussian(rng,shape):return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2.)
def ar(rng,rate,n=H):
    z=gaussian(rng,(*rate.shape,n))
    sd=np.sqrt(np.maximum(0.,1.-abs(rate)**2))
    for j in range(1,n):z[...,j]=rate*z[...,j-1]+sd*z[...,j]
    return z
def frequency(u,scale,sign):return scale*(1.+.55*sign*u)
def truth(u,scale,sign):return -np.expm1(-STEP*frequency(u,scale,sign))
def simulate(n,rng,scale,sign,law,channels=P,expose=False,controls=None):
    if law not in KNOWN or sign not in (-1,1)or scale<=0.:raise ValueError('profile')
    u=rng.uniform(-1.,1.,n)if controls is None else np.asarray(controls,float)
    q=frequency(u,scale,sign)
    shape=(n,2)
    # One fixed complex vector per pair. Normalize the mean channel power.
    gains=np.exp(.24*rng.normal(size=(n,channels)))*char(rng.uniform(-np.pi,np.pi,size=(n,channels)))
    gains/=np.linalg.norm(gains,axis=1,keepdims=True)
    gains*=np.exp(.10*rng.normal(size=(n,1))-.01)
    a=np.broadcast_to(gains[:,None,:],(*shape,channels)).copy()
    drift=np.repeat(rng.uniform(-1.7,1.7,size=(n,1)),2,axis=1)
    if law=='mismatch':
        a[:,1]*=np.exp(.2*rng.normal(size=(n,1))-.04)
        drift[:,1]+=.4*rng.normal(size=n)
    M=8 if law=='window'else 1
    time=(np.arange(M*H)+.5)/M
    omega=drift[:,:,None]*time
    W=np.cumsum(rng.normal(size=(*shape,H*M)),axis=2)*np.sqrt(q[:,None,None]/M)
    theta=omega+W+rng.uniform(-np.pi,np.pi,size=(*shape,1))
    signal=char(theta).reshape(*shape,H,M).mean(-1)
    if law=='window':
        signal*=char(.16*rng.normal(size=signal.shape))*(1.+.11*rng.normal(size=signal.shape))
    carrier=a[:,:,None,:]
    expected=signal[...,None]*carrier
    noise=.4/np.sqrt(channels)*gaussian(rng,expected.shape)
    if law in ('colored','window','mismatch'):
        # Moving transducer noise in the signal direction, at nearby frequency.
        rate=.86*char(drift+.2)
        noise+=.52*ar(rng,rate)[...,None]*carrier
    if law=='swap':
        # At each u the Gaussian interferer reproduces the covariance of
        # the opposite slope. The two signed examples match at second order.
        rate=np.exp(-.5*frequency(u,scale,-sign))[:,None]*char(drift)
        noise+=ar(rng,rate)[...,None]*carrier
    if law=='bounded':
        g=char(rng.uniform(-np.pi,np.pi,size=(*shape,H+4)))
        z=sum(g[:,:,k:k+H]for k in range(5))/np.sqrt(5.)
        noise+=.8*char(drift[:,:,None]*I)[...,None]*z[...,None]*carrier
    y=expected+noise
    if expose:return u,y,dict(signal=expected,gain=a,drift=drift,noise=noise,q=q)
    return u,y
@lru_cache(None)
def required():
    pairs=set(ORDERS)
    pairs.update((a,L+STEP)for a,L in ORDERS)
    pairs.update((j,j)for j in range(6))
    pairs.update(((1,3),(3,5)))
    pairs.update(NULLS)
    pairs.update((0,L)for L in range(1,H))
    return tuple(sorted(pairs))
def scalar_fields(z,pairs=required(),lagmax=H-1):
    """Per-channel fourth cumulants, averaged after computation."""
    n,r,k,p=z.shape
    R={};links={}
    for d in range(lagmax+1):
        links[d]=z[:,:,d:,:]*z[:,:,:k-d,:].conj()
        R[d]=links[d].mean(2)
    B={d:np.mean((a[:,0]*a[:,1].conj()).real,axis=1)for d,a in R.items()}
    C={}
    for a,L in pairs:
        w=links[a]
        u=k-a-L
        Q=np.mean((w[:,:,:u,:]*w[:,:,L:L+u,:].conj()).real,axis=(1,2,3))
        C[a,L]=B[a]+B[L]-Q
    return B,C
def spatial_fields(z,pairs=required()):
    """Integrate all directions without generating random directions."""
    n,r,k,p=z.shape
    if r!=2 or k!=H or not np.iscomplexobj(z):raise ValueError('paired input')
    B={};B0={};links={}
    for d in range(k):
        x=z[:,:,d:];y=z[:,:,:k-d]
        matrix=(x.transpose(0,1,3,2)@y.conj())/(k-d)
        diag=matrix.diagonal(axis1=2,axis2=3).sum(-1)
        total=np.sum((matrix[:,0]*matrix[:,1].conj()).real,axis=(1,2))
        B[d]=.5*(total+(diag[:,0]*diag[:,1].conj()).real)
        B0[d]=.25*np.sum(abs(diag)**2+np.sum(abs(matrix)**2,axis=(2,3)),axis=1)
        links[d]=np.sum(x*y.conj(),axis=3)
    def Q(a,L,trim=0):
        length=k-a-L
        if 2*trim>=length:raise ValueError('short history')
        x=links[a];y=links[L]
        sl=slice(trim,length-trim)
        return .5*np.mean((x[:,:,sl]*x[:,:,L+trim:L+length-trim].conj()+
                            y[:,:,sl]*y[:,:,a+trim:a+length-trim].conj()).real,axis=(1,2))
    T={k0:Q(*k0)for k0 in pairs}
    C={(a,L):B[a]+B[L]-v for (a,L),v in T.items()}
    biased={(a,L):B0[a]+B0[L]-v for (a,L),v in T.items()}
    def single(l,k):
        a=k-l;b=k+l
        return Q(a,b,l)-.5*(Q(a,a,2*l)+Q(b,b))
    J={k:single(1,k)for k in (2,4)}
    return B,C,B0,biased,J
def combine(z):
    if not np.isfinite(z).all():raise ValueError('nonfinite')
    b,c,plugin,biased,j=spatial_fields(z)
    s,k=scalar_fields(z)
    f,_=scalar_fields(unit(z),pairs=(),lagmax=H-1)
    out={}
    def create(key,x,y):
        u=np.column_stack(x);v=np.column_stack(y)
        out[key]=np.stack([u,u-v],axis=-1)
    for key,v in [('phase',f),('second',b),('second_plugin',plugin),('second_channel',s)]:
        create(key,[v[1]],[v[3]])
        create(key+'_all',[v[L]for a,L in POWERS],[v[L+STEP]for a,L in POWERS])
    for key,v in [('sphere',c),('channel',k),('plugin',biased)]:
        create(key+'_classical',[v[0,0]],[v[2,2]])
        create(key+'_symmetric',[v[1,1]],[v[3,3]])
        create(key+'_power',[v[0,1]],[v[0,3]])
        create(key+'_lags',[v[a,L]for a,L in POWERS],[v[a,L+STEP]for a,L in POWERS])
        create(key+'_all',[v[a,L]for a,L in ORDERS],[v[a,L+STEP]for a,L in ORDERS])
        controls=np.column_stack([v[a,L]-v[0,L]for a,L in NULLS])
        z0=np.stack([np.zeros_like(controls),controls],axis=2)
        out[key+'_cv']=np.concatenate([out[key+'_lags'],z0],axis=1)
    create('single',[j[2]],[j[4]])
    if not all(np.isfinite(v).all()for v in out.values()):raise ArithmeticError('moments')
    return out
