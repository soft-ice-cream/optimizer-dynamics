"""Integrate velocity and endpoint angular disturbance jointly on two grids."""
from rotorx_condition import *
MODES=('clock','band','independent','reverse','jitter','slope')
def amplitudes(O,z):
    return O['a']+abs(z**O['mult']-O['v'])**2/O['d']
def cap(O):
    return O['a']+(1.-abs(O['v']))**2/O['d']
def limit(O,j):
    return {k:v if k=='mult'else v[j,None]for k,v in O.items()}
def angles(variances,m,extent,refine):
    sigma=np.sqrt(np.asarray(variances))
    step=min(.110/m,.62*sigma.min())
    half=int(np.ceil(extent*sigma.max()/step))*refine
    x=np.linspace(-extent*sigma.max(),extent*sigma.max(),2*half+1)
    p=np.exp(-.5*(x[:,None]/sigma)**2)
    p[[0,-1]]*=.5;p/=p.sum(0)
    return char(x)[None],p
def chunk(x,y,carrier,nu,densities,refine,extent):
    m=y['mult']
    cx=cap(x);cy=cap(y)
    carrier=carrier[:,None]
    def prepare(variances):
        z,p=angles(variances,m,extent,refine)
        t=z*carrier
        rx=(cx/amplitudes(x,t))**nu
        delta=t**m-y['v']
        a=y['a']+abs(delta)**2/y['d']
        ry=(cy/a)**nu
        mu=y['base']+y['w']*delta
        w=angular(mu,y['c']*a,nu)
        return p,rx,ry,w,mu
    def moments(weight,u,v):
        return np.column_stack([weight.sum(1),np.einsum('ij,ij->i',weight,u),np.einsum('ij,ij->i',weight,v)])
    q,jitter,slope=densities
    p,a,b,u,v=prepare([q,jitter])
    global_0=(cx/amplitudes(x,carrier))**nu
    out={}
    out['clock']=moments(b*a*p[:,0],u,v)
    out['jitter']=moments(b*a*p[:,1],u,v)
    out['reverse']=moments(b*a[:,::-1]*p[:,0],u,v)
    target=moments(b*p[:,0],u,v)
    out['band']=target*global_0
    out['independent']=target*(a@p[:,0,None])
    if slope==q:out['slope']=out['clock']
    else:
        p,a,b,u,v=prepare([slope])
        out['slope']=moments(b*a*p[:,0],u,v)
    return out
def integrate(X,Y,U,V,h,seconds,refine=1,cutoff=38.):
    n,N=X['d'].shape
    nu=X['nu']
    z=char(2.*np.pi*(H-1+h)*np.arange(N)/N)
    x=observation(X,U);y=observation(Y,V)
    prior=X['logp']+Y['logp']
    base=prior-nu*np.log(amplitudes(x,z)*amplitudes(y,z))
    upper=prior-nu*np.log(cap(x)*cap(y))
    ref=base.max(1)
    # This bound is valid for arbitrary angular displacements of the two bands.
    i,j=np.nonzero(upper>=ref[:,None]-cutoff)
    ix=selected(x,(i,j));iy=selected(y,(i,j))
    t=h*seconds/.2
    params=(.001*t,.004,.001*t*t/4.)
    gap=upper[i,j]-ref[i]
    extent=max(10.,np.sqrt(2.*(cutoff+np.max(gap))))
    rows=[]
    for sl in parts(len(i),768):
        rows.append(chunk(limit(ix,sl),limit(iy,sl),z[j[sl]],nu,params,refine,extent))
    values=mixed(rows)
    scale=np.exp(gap)
    out={};tail=np.zeros(n)
    for mode in MODES:
        total=indexed_sum(i,values[mode]*scale[:,None],n)
        if not np.isfinite(total).all()or np.min(total[:,0].real)<=0.:raise ArithmeticError('mass')
        out[mode]=total[:,1:]/total[:,:1]
        tail=np.maximum(tail,N*np.exp(-cutoff)/total[:,0].real)
    out.update(tail=tail,width=np.bincount(i,minlength=n),extent=np.full(n,extent))
    return out
def finite(history,current,m,gaps,seconds,N,refine=1,size=16):
    rows=[]
    for sl in parts(len(history),size):
        X,Y,u=fields(history[sl],current[sl],m,N,'ridge')
        v=[integrate(X,Y,u[:,:,j,0],u[:,:,j,1],h,seconds,refine)for j,h in enumerate(gaps)]
        rows.append({k:np.stack([r[k]for r in v],axis=1)for k in v[0]})
    return mixed(rows)
def path_finite(tag,m):return CACHE/f'finite_velocity_{tag}_{m}.npz'
def compute_finite(tag,m,pilot=False):
    dest=path_finite(tag,m)
    if not pilot and dest.exists():return
    d,x,u=arrays(tag,m)
    dt=DURATION.get(tag,.2)
    N=2048 if m==2 else 4096
    idx=np.arange(4,len(x),83)
    if pilot:x=x[idx];u=u[idx];idx=np.arange(len(x))
    start=time.perf_counter()
    obs=finite(x,u,m,GRIDS[tag],dt,N)
    elapsed=time.perf_counter()-start
    higher=finite(x[idx],u[idx],m,GRIDS[tag],dt,N*2,2)
    errors={k:abs(obs[k][idx]-higher[k]).max()for k in MODES}
    row=dict(tag=tag,m=m,N=N,n=len(x),seconds=elapsed,width=obs['width'].mean(),peak=obs['extent'].max(),
             tail=obs['tail'].max(),**errors)
    print(tag,m,N,round(elapsed,2),round(row['width'],1),round(row['peak'],2),row['tail'],max(errors.values()),flush=True)
    if not pilot:
        if max(errors.values())>2.e-5 or row['tail']>1.e-7:raise ArithmeticError(row)
        data0={key:a.reshape(len(x)//4,4,*a.shape[1:])for key,a in obs.items()}
        archive(dest,dict(**data0,note=d['note'],grid=GRIDS[tag]))
        write(f'condition_finite_cost_{tag}_{m}',[row])
    return row
def main(mode,tags):
    pilot=mode=='pilot'
    if mode not in ('run','pilot'):raise ValueError(mode)
    rows=[compute_finite(tag,m,pilot)for tag in tags for m in (2,3,4)]
    if pilot:write('condition_finite_pilot',rows)
if __name__=='__main__':main(sys.argv[1],sys.argv[2:]or TEST)
