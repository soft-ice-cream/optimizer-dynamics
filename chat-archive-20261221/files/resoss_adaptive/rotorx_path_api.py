"""Single-channel prediction with an explicitly supplied velocity and diffusion prior.

Calling predict does not load any dataset, labels, trigger or fold information.
archive_calibration is a separate helper for replaying the study parameters.
"""
from rotorx_api import inputs
from rotorx_path_adapt import adapted_one
from rotorx_path_nodes import decompose
from rotorx_prior import CENTERS, WIDTH, STEP, K, UNIFORM, PSEUDO, evidence, weights_matrix
from rotorx_tangent import *
from dataclasses import dataclass
@dataclass(frozen=True)
class Calibration:
    mass:tuple
    per_second:float
    kernel:str='brown'
    correlation:float=1.
    def __post_init__(self):
        p=np.asarray(self.mass,dtype=float)
        if p.shape!=(K,)or np.min(p)<0 or not np.isclose(p.sum(),1.,atol=1.e-10,rtol=0.):
            raise ValueError('invalid velocity mixture')
        if not 0.<=self.per_second<np.inf:raise ValueError('invalid diffusion rate')
        if self.kernel not in ('brown','jitter')or not -1.<=self.correlation<=1.:raise ValueError('path law')
        object.__setattr__(self,'mass',tuple(map(float,p)))
def archive_calibration(fold,key='rate'):
    mapping={'rate':('brown',1.),'white_rate':('jitter',1.),'split':('brown',0.)}
    if key not in mapping or not isinstance(fold,(int,np.integer))or not 0<=fold<24:raise ValueError
    mass=weights_matrix()[fold]
    source=[r for r in read('prior_train')if int(r['fold'])==fold and r['method']==key]
    if len(source)!=1:raise ArithmeticError
    return Calibration(tuple(mass),float(source[0]['q'])/STEP,*mapping[key])
@lru_cache(32)
def prior(profile,step,N,velocity=0.):
    # Same periodic kernel and uniform floor as the main experiment.
    t=2.*np.pi*np.arange(N)/N
    d=angle(t[None,:]-step*CENTERS[:,None])
    w=np.sqrt((step*WIDTH)**2+velocity)
    if w>1.:raise ValueError('velocity prior too wide for this grid')
    u=sum(np.exp(-.5*((d+2.*np.pi*j)/w)**2)for j in (-2,-1,0,1,2))
    u/=u.mean(axis=1,keepdims=True)
    return UNIFORM+(1.-UNIFORM)*(np.array(profile.mass)@u)
def grid(x,r,m,h):
    z=evaluate(x,r,m,h,methods=('speed',))
    flag=(invariant(z,m)>1.e-5)|(z['missing']>5.e-10)
    return np.where(flag,8192,4096)
def first_order(x,r,m,h,step,profile,N):
    n=len(x)
    density=prior(profile,step,N)
    z=evaluate(x,r,m,h,N=N,limit=30. if N==4096 else 35.,
            prior=(np.log(density)[None,:],np.zeros(n,int)),methods=(profile.kernel,))
    return z['base'],combine(z,profile.kernel,m,profile.correlation)
def full(x,r,m,h,step,profile,N):
    q=step*profile.per_second
    t=H-1+h
    a,b,rate=decompose(t,profile.kernel,profile.correlation)
    X=a*np.sqrt(q);Y=b*(m*np.sqrt(q))
    density=prior(profile,step,N,rate*q)
    half=0 if profile.correlation==1. else 32
    def obs(z,s):
        return adapted_one(z,s,m,t,N,.08,q,X,Y,density,half=half)['mean'][0]
    return np.array([obs(z,s)for z,s in zip(x,r)])
def predict(history,current,m,h,seconds,profile,method='finite',N=None):
    """Return E[unit target] for one gap. history [B,12,2], current [B]."""
    x,r=inputs(history,current,m,h)
    if method not in ('finite','linear','constant'):raise KeyError(method)
    if not isinstance(profile,Calibration)or not .05-1.e-12<=seconds<=.3+1.e-12:raise ValueError
    if N not in (None,4096,8192):raise ValueError('N')
    nodes=grid(x,r,m,h)if N is None else np.full(len(x),N)
    out=np.full(len(x),np.nan+1j*np.nan)
    for size in np.unique(nodes):
        j=nodes==size
        if method=='finite'and profile.per_second>0.:
            p=full(x[j],r[j],m,h,seconds,profile,int(size))
        else:
            base,increment=first_order(x[j],r[j],m,h,seconds,profile,int(size))
            p=base if method=='constant'else bound(base+seconds*profile.per_second*increment)
        out[j]=p
    if not np.isfinite(out).all()or abs(out).max()>1.000001:raise ArithmeticError
    return out
def calibrate(history,references,targets,record_weight=1.,kernel='brown',correlation=1.):
    """Train on 0.2 s, order two histories and observed training queries.

    references and targets have columns at lags [1,2,4,8]. Set record_weight
    to 1/channels when balanced channels repeat the same acquisition.
    """
    if not 0.<record_weight<=1.:raise ValueError('record_weight')
    refs=np.asarray(references);response=np.asarray(targets)
    if refs.shape!=(len(history),4)or refs.shape!=response.shape:raise ValueError('query shape')
    if not np.iscomplexobj(response)or not np.isfinite(response).all():raise ValueError('complex targets')
    x,_=inputs(history,refs[:,0],2,1)
    values=(1.-UNIFORM)*evidence(x)
    p=np.ones(K)/K
    for j in range(800):
        votes=record_weight*p*(values.T@(1./(UNIFORM+values@p)))+PSEUDO/K
        updated=votes/votes.sum()
        gap=abs(updated-p).max()
        p=updated
        if gap<1.e-10:break
    profile=Calibration(tuple(p),0.,kernel,correlation)
    base=np.empty_like(refs,dtype=complex);slope=base.copy()
    for j,h in enumerate(HORIZONS):
        _,r=inputs(x,refs[:,j],2,h)
        sizes=grid(x,r,2,h)
        for size in np.unique(sizes):
            sel=sizes==size
            base[sel,j],slope[sel,j]=first_order(x[sel],r[sel],2,h,STEP,profile,int(size))
    numerator=np.sum((slope.conj()*(unit(response)-base)).real)
    denominator=np.sum(abs(slope)**2)
    q=max(0.,float(numerator/denominator))if denominator>1.e-20 else 0.
    return Calibration(tuple(p),q/STEP,kernel,correlation)
