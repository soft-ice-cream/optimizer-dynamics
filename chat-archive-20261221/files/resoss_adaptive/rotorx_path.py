"""Finite-variance angular prediction by positive path quadrature.

After exact common-velocity marginalization, the residual mode is integrated
with a symmetric positive rule. A frequency envelope bounds the posterior
mass of omitted grid points for the chosen rule, excluding cubature error.
"""
from rotorx_path_nodes import *
from rotorx_prior import WIDTH,CENTERS,UNIFORM,weights_matrix
@lru_cache(32)
def blur(step,N,extra):
    grid=2.*np.pi*np.arange(N)/N
    d=angle(grid[None,:]-step*CENTERS[:,None])
    width=np.sqrt((step*WIDTH)**2+extra)
    if width>1.:raise ValueError('Use a wider wrapping range')
    u=sum(np.exp(-.5*((d+2.*np.pi*j)/width)**2)for j in (-2,-1,0,1,2))
    u/=u.mean(axis=1,keepdims=True)
    return UNIFORM+(1.-UNIFORM)*(weights_matrix()@u)
@lru_cache(None)
def radial_table(h):
    levels=np.linspace(0.,H,65537)
    return angular(levels,h)
def lookup(r,h):
    v=radial_table(h)
    a=r*((len(v)-1.)/H)
    i=np.minimum(a.astype(np.int64),len(v)-2)
    return v[i]+(a-i)*(v[i+1]-v[i])
def upper(r,n,c):
    # Triangle inequality for the acute angle between complex lines.
    # For a fixed latent datum and path node, c lower-bounds the cosine
    # between the static and dynamic normalized harmonic vectors.
    u=np.minimum(r/n,1.)
    v=c*np.sqrt(u)+np.sqrt((1.-u)*max(0.,1.-c*c))
    return n*np.minimum(1.,np.where(u<c*c,v*v,1.))
def observe(hist,ref,m,t,N,h,weights,angles,prior,tolerance,limit,reference_weights=None):
    n=len(hist)
    x=unit_energy(np.column_stack([hist[:,:,0],ref]))
    y=unit_energy(hist[:,:,1])
    grid=phases(N,t)
    idx=(np.arange(N)*m)%N
    rx=abs(np.fft.fft(x[:,:H],n=N)+x[:,H,None]*grid[:,H])**2
    ry=abs(np.fft.fft(y,n=N)[:,idx])**2
    b=H+h
    def lik(v,x0):return (1./(b+x0-v))**(H+x0)
    static=lik(rx,1)*lik(ry,0)*prior
    px,py=angles
    # Transposed for repeated small GEMMs.
    ux=char(-px).T.copy()
    uy=char(-py[:,:-1]).T.copy()
    ty=char(py[:,-1])
    cx=float(np.min(abs(ux.mean(axis=0))))
    cy=float(np.min(abs(uy.mean(axis=0))))
    envelope=lik(upper(rx,H+1,cx),1)*lik(upper(ry,H,cy),0)*prior
    def integrate(mask):
        keep,j=np.nonzero(mask)
        p=np.zeros(n,complex);mass=np.zeros(n)
        paths=np.zeros((n,len(weights)))
        count=np.bincount(keep,minlength=n)
        msize=max(32,min(8192,131072//len(weights)))
        for part in parts(len(keep),msize):
            a=keep[part];b0=j[part];c=idx[b0]
            sx=(x[a]*grid[b0])@ux
            sy=(y[a]*grid[c,:H])@uy
            dx=abs(sx)**2;dy=abs(sy)**2
            amplitude=lik(dx,1)*lik(dy,0)
            change=np.r_[0,1+np.flatnonzero(a[1:]!=a[:-1])]
            paths[a[change]]+=np.add.reduceat(amplitude*prior[a,b0,None],change,axis=0)
            w=amplitude*weights
            total=w.sum(axis=1)*prior[a,b0]
            signal=((w*lookup(dy,h)*sy)@ty)*(grid[c,-1].conj()*prior[a,b0])
            p+=sum_group(signal,a,n)
            mass+=np.bincount(a,weights=total,minlength=n)
        return p,mass,count,paths
    if tolerance==0:
        first=np.ones_like(static,dtype=bool)
    else:
        first=static>=static.max(axis=1,keepdims=True)*np.exp(-limit)
    weighted,mass,count,paths=integrate(first)
    envelope[first]=0.
    initial=envelope.sum(axis=1)/mass
    if tolerance and np.any(initial>tolerance):
        # Keep a second set of frequencies if the geometric envelope cannot
        # yet certify the specified error. Sorting is only needed for these rows.
        more=np.zeros_like(first)
        for i in np.flatnonzero(initial>tolerance):
            j=np.argsort(envelope[i])
            c=np.cumsum(envelope[i,j])
            k=np.searchsorted(c,tolerance*mass[i],side='right')
            more[i,j[k:]]=True
        p2,m2,n2,z2=integrate(more)
        weighted+=p2;mass+=m2;count+=n2;paths+=z2
        envelope[more]=0.
    ratio=envelope.sum(axis=1)/mass
    if tolerance is not None and np.max(ratio)>tolerance+1.e-10:raise ArithmeticError('Uncertified tail')
    value=weighted/mass
    if not np.isfinite(value).all()or np.max(abs(value))>1.00001:raise ArithmeticError
    normalized=paths/mass[:,None]
    probs=normalized*weights
    assert np.max(abs(probs.sum(1)-1.))<1.e-8
    if reference_weights is None:reference_weights=weights
    return dict(mean=value,logmass=np.log(mass/N),count=count,bound=ratio,initial=initial,
                diversity=1./np.sum(probs**2/reference_weights,axis=1),peak=probs.max(axis=1))
def finite(hist,ref,m,gap,q,step=.2,fold=None,kind='brown',c=1.,half=32,
           seed=2300840000,N=4096,tolerance=1.e-6,limit=16.,remove=True,h=.08):
    if q<0. or gap not in HORIZONS or len(hist)!=len(ref) or m not in (2,3,4):raise ValueError
    t=H-1+gap
    if q==0.:
        x=np.zeros((1,H+1));y=x;w=np.ones(1);velocity=0.
    else:
        x,y,w,velocity=nodes(t,m,kind,c,half,seed,remove)
    phase=(x*np.sqrt(q),y*np.sqrt(q))
    def part(j):
        p=blur(step,N,q*velocity)[fold[j]] if fold is not None else np.ones((len(ref[j]),N))
        return observe(hist[j],ref[j],m,t,N,h,w,phase,p,tolerance,limit)
    return mixed([part(j)for j in parts(len(hist),32)])
def benchmark():
    from rotorx_prior_data import active_rows
    rng=np.random.default_rng(2300843301)
    d,fold=active_rows('rotor',4)
    idx=rng.choice(len(fold),128,replace=False)
    h=d['hist'][idx];r=d['ref'][idx,-1]
    for m in (4,):
        for k,c,q,half in [('brown',1.,0.,32),('brown',1.,.0003,16),('brown',1.,.0003,32),
                     ('brown',1.,.0003,0),('brown',0.,.0003,32),('jitter',1.,.0015,32)]:
            t=time.perf_counter()
            z=finite(h,r,m,8,q,fold=fold[idx],kind=k,c=c,half=half)
            print(k,c,q,half,'seconds',round(time.perf_counter()-t,3),'active',round(z['count'].mean(),2),
                  'tail',np.max(z['bound']),'initial',np.quantile(z['initial'],[.5,.9,1.]),flush=True)
            if q==0.:original=z['mean']
            if c==1. and k=='brown'and half==16:ref=z['mean']
            if q:print('shift from static',rms((z['mean']-original)[:,None],0)[0],'from q16',rms((z['mean']-ref)[:,None],0)[0])
if __name__=='__main__':benchmark()
