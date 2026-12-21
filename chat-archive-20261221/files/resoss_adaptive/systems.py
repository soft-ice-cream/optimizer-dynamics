"""Average histories, three-point slow-angle quadrature and physical subgroup sampling."""
from common import *
from levels import iso,init,setup,rows,noise,couple,low_independent,low_path,forecast,GRID,H,high,future
from harmonic import band
from cost import horizon

def params(n,seed,stress,sector=None):
    p=setup(n,seed,stress)
    if sector is not None:
        # Condition on the discrete physical switches. Redraw only the independent sign/amplitude.
        p['shared'][:]=sector in (2,4)
        p['nonlinear'][:]=sector in (3,4)
        g=np.random.default_rng(seed+8)
        p['kappa']=p['nonlinear']*g.uniform(.28,.96,n)*g.choice([-1.,1.],n)
    return p
def strang(p,wr,eps):
    """Symmetric splitting of the continuous averaged generator, only for the history."""
    w,rot=wr
    det=np.exp(1j*p['delta'][:,None]*np.array([0.,eps]))
    linear=np.exp(-p['gamma']*eps)*det
    k=.5j*eps*p['kappa']/np.sqrt(2.)
    def half(x):
        a,b=x.T
        u=a+.5*k*a.conj()*b;v=b+.25*k*a*a
        return np.stack([a+k*u.conj()*v,b+.5*k*u*u],-1)
    z=[init(p)]
    for noise,phase in zip(w,rot):z.append(half((linear*half(z[-1])+det*noise)*phase))
    return np.stack(z,1)
def deterministic(p,z,eps,mode):
    if mode in ('avg','none','d3','d8'):return forecast(p,z,eps,mode)
    if mode=='undamped':
        return np.stack(list(horizon(p,z,eps,GRID,'undamped').values()),axis=1)
    if mode in ('band','band3','wrong'):
        # The aggregate frequencies are unchanged with a shared clock or no coupling.
        method='3' if mode=='band3' else 'undamped'
        active=p['nonlinear']&(~p['shared'])
        if not active.any():
            return np.stack(list(horizon(p,z,eps,GRID,method).values()),axis=1)
        if active.all():
            return np.stack(list(band(p,z,eps,GRID,method,mode=='wrong').values()),axis=1)
        result=np.empty((len(z),4,3),complex)
        for mask in [active,~active]:
            r=rows(p,mask)
            v=band(r,z[mask],eps,GRID,method,mode=='wrong') if mask is active else horizon(r,z[mask],eps,GRID,method)
            result[mask]=np.stack(list(v.values()),1)
        return result
    raise KeyError(mode)
def coarse(p,wr,eps,mode):
    if mode in ('strang','strangband'):
        s=strang(p,wr,eps)
    else:
        scheme='d3' if mode=='band3' else mode if mode in ('d3','d8','none') else 'avg'
        s=low_path(p,*wr,eps,scheme)
    kind={'strang':'avg','strangband':'band'}.get(mode,mode)
    return s,deterministic(p,s[:,-1],eps,kind)
def arrays(n,seed,tag,mode='avg',sector=None,paired=False):
    eps,stress=CASES[tag]
    p=params(n,seed,stress,sector)
    obs=noise(p,seed+2,12)
    if paired:
        x,rec=high(p,seed+1,eps,H,True)
        y=future(p,x[:,-1],seed,eps,'step')
        wr=couple(p,rec,eps)
    else:wr=low_independent(p,seed+1,eps)
    s,m=coarse(p,wr,eps,mode)
    return ((x+obs,y),(s+obs,m)) if paired else (s+obs,m)
def get_mean(n,seed,tag,mode='avg',sector=None,paired=False):
    data=arrays(n,seed,tag,mode,sector,paired)
    if paired:return tuple(net.gradient(x) for x in data)
    return net.gradient(data)
def check():
    from bridge import F
    net.select('old')
    errors={}
    for tr,(eps,stress) in CASES.items():
        a,b=paired(96,99079,eps,stress)
        h,l=get_mean(96,99079,tr,paired=True)
        v=get_mean(96,99079,tr)
        truth=net.batch(96,99079,stress,None,'avg',eps=eps)
        errors[tr]=max(abs(h-a).max(),abs(l-b).max(),abs(v-truth).max())
    p=params(512,99082,False)
    s=init(p)
    a=deterministic(p,s,.06,'band')
    ref=np.stack(list(band(p,s,.06,GRID,'undamped').values()),axis=1)
    errors['band']=abs(a-ref).max()
    mask=p['shared'] | ~p['nonlinear']
    errors['degenerate']=abs(a[mask]-forecast(p,s,.06,'avg')[mask]).max()
    mask=~p['nonlinear']
    wr=low_independent(p,57889,.06)
    errors['split_no_coupling']=abs((low_path(p,*wr,.06,'avg')-strang(p,wr,.06))[mask]).max()
    assert max(errors.values())<1.e-11
    record('systems_check',errors)
    print(errors)
if __name__=='__main__':check()
