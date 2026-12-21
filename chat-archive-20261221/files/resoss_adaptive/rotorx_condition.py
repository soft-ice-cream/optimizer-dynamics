"""Full integration over a constant carrier when contemporaneous peers are observed.

The trigonometric sum is unconditional on the point velocity estimate.
Spatial ridge and the improper covariance prior retain analytic likelihoods.
"""
from rotorx_spatial import *
from rotorx_drop import check
D=H+.08
def profile(data,multiplier,N,prior,nu):
    """Sufficient statistics per frequency, no queries."""
    y=data
    G=y.transpose(0,2,1).conj()@y+np.eye(S)*prior[:,None,:]
    idx=(np.arange(N)*multiplier)%N
    z=np.fft.fft(y,n=N,axis=1)[:,idx,:]
    inv=np.linalg.inv(G[:,1:,1:])
    beta=(inv@G[:,1:,0,None])[:,:,0]
    c=(G[:,0,0]-np.sum(G[:,0,1:]*beta,axis=1)).real
    z0=z[:,:,0];z=z[:,:,1:]
    u=z.conj()@inv.transpose(0,2,1)
    d=D-np.sum(z*u,axis=2).real
    r=z0-np.sum(z*beta[:,None,:],axis=2)
    df=d-abs(r)**2/c[:,None]
    if np.min(df)<.08-1.e-7 or np.min(c)<=0.:raise ArithmeticError('matrix projection')
    return dict(c=c[:,None]-abs(r)**2/d,d=d,w=r/d,u=u,beta=beta,inv=inv,nu=nu,
                logp=-nu*np.log(df)-np.log(d),history=-nu*np.log(df),mult=multiplier)
def observation(F,o):
    a=np.einsum('ni,nij,nj->n',o,F['inv'],o.conj()).real
    b=np.einsum('ni,nki->nk',o,F['u'])
    base=np.sum(o*F['beta'],axis=1)
    return dict(a=1.+a[:,None],v=b,d=F['d'],c=F['c'],w=F['w'],base=base[:,None],mult=F['mult'])
def delta_terms(O,carrier):
    n=O['mult'];z=carrier**n
    t=O['w']*z
    dy=z-O['v']
    cross=z*O['v'].conj()
    A=O['a']+abs(dy)**2/O['d']
    mean=O['base']+O['w']*dy
    return (A,2.*n*cross.imag/O['d'],2.*n*n*cross.real/O['d'],
             mean,1j*n*t,-n*n*t)
def selected(O,idx):
    a,b=idx
    return {k:(v[a,b if v.shape[1]>1 else 0]if k!='mult'else v)for k,v in O.items()}
def indexed_sum(j,v,n):
    out=np.zeros((n,*v.shape[1:]),v.dtype)
    np.add.at(out,j,v)
    return out
def response(params,scale,nu):
    """Cartesian and angular first/second derivatives with respect to the query phase."""
    a,b,c,u,v,w=params
    r=abs(u)**2;s=2.*(u.conj()*v).real;t=2.*(abs(v)**2+(u.conj()*w).real)
    q=r+a*scale
    l=(s+b*scale)/q;h=(t+c*scale)/q
    f=r/q;g=s/q-f*l;k=t/q-f*h-2.*g*l
    spl=angular_kernel(nu)
    K=spl(f);L=spl(f,1);M=spl(f,2)
    m=K/np.sqrt(q)
    r1=(L*g-.5*l*K)/np.sqrt(q)
    r2=(M*g*g+L*k-l*L*g+(.75*l*l-.5*h)*K)/np.sqrt(q)
    z=np.column_stack([u*m,u])
    p=np.column_stack([u*r1+v*m,v])
    d=np.column_stack([u*r2+2.*v*r1+w*m,w])
    return z,p,d
def evaluate(X,Y,U,V,h,queries=None,cutoff=36.,details=False):
    if X['nu']!=Y['nu']:raise ValueError('degrees')
    nu=X['nu'];n,N=X['d'].shape
    z=char(2.*np.pi*(H-1+h)*np.arange(N)/N)
    x=observation(X,U);y=observation(Y,V)
    def term(o):
        delta=z[None,:]**o['mult']-o['v']
        return o['a']+abs(delta)**2/o['d']
    logp=X['logp']+Y['logp']-nu*(np.log(term(x))+np.log(term(y)))
    maximum=logp.max(1)
    sel=np.nonzero(logp>=maximum[:,None]-cutoff)
    i,j=sel
    px=selected(x,sel);py=selected(y,sel)
    vx=delta_terms(px,z[j]);vy=delta_terms(py,z[j])
    mass=np.exp(logp[sel]-maximum[i])
    norm=np.bincount(i,weights=mass,minlength=n)
    prob=mass/norm[i]
    def mean(u):
        return indexed_sum(i,u*prob.reshape((-1,)+(1,)*(u.ndim-1)),n)
    def derivatives(a,b,c):
        p=-nu*b/a
        return p,-nu*c/a+(1.+1./nu)*p**2
    sx,tx=derivatives(*vx[:3]);sy,ty=derivatives(*vy[:3])
    f,d,k=response(vy,py['c'],nu)
    base=mean(f);res=f-base[i]
    first=.5*mean(res*tx[:,None])
    band=.5*mean(k+2.*d*sy[:,None]+res*ty[:,None])
    cross=mean(d*sx[:,None]+res*(sx*sy)[:,None])
    posterior_x=abs(mean(char(2.*np.pi*j/N)))
    posterior_y=abs(mean(z[j]**Y['mult']))
    out=dict(static=base,x=first,y=band,cross=cross,
       width=np.bincount(i,minlength=n),tail=N*np.exp(-cutoff)/norm,
       quality=np.column_stack([posterior_x,posterior_y]))
    if queries is not None:
        # Full re-evaluation, for checking finite differences of all tangent directions.
        for name,(dx,dy,mass0)in queries.items():
            values=[];weights=[]
            for a,b,e in zip(dx,dy,mass0):
                cx=delta_terms(x,z[None,:]*char(a));cy=delta_terms(y,z[None,:]*char(b))
                mu=cy[3]
                values.append(np.stack([angular(mu,y['c']*cy[0],nu),mu],axis=-1))
                weights.append(X['logp']+Y['logp']-nu*np.log(cx[0]*cy[0])+np.log(e))
            p=softmax(np.stack(weights,axis=-1),axis=(1,2))
            out[name]=np.sum(p[...,None]*np.stack(values,axis=2),axis=(1,2))
    if details:
        def lim(o):return np.log(o['a']+(1.-abs(o['v']))**2/o['d'])
        cap=X['logp']+Y['logp']-nu*(lim(x)+lim(y))
        out['width_extra']=np.sum(cap>=maximum[:,None]-26.,axis=1)
    if not all(np.isfinite(a).all()for a in out.values()):raise ArithmeticError
    return out
def fields(history,current,m,N,kind,rate=None):
    if current.ndim!=4 or current.shape[1]!=3 or current.shape[3]!=2:raise ValueError('peers only')
    x,_,amplitude=check(history,current[:,:,0],m,1)
    u=current/amplitude[:,1:,None,:]
    if kind=='diagonal'and rate is None:rate=velocity(x,m)[0]
    def make(j,n):
        raw=x[:,:,:,j].transpose(0,2,1)
        z=raw
        if kind=='diagonal':z=raw*char(-n*rate[:,None,None]*I[None,:,None])
        prior,nu=prior_diagonal(z,kind)
        return profile(raw,n,N,prior,nu)
    return make(0,1),make(1,m),u
def batch(history,current,m,gaps,N,kind,rate=None,details=False,size=24):
    rows=[]
    for sl in parts(len(history),size):
        X,Y,u=fields(history[sl],current[sl],m,N,kind,None if rate is None else rate[sl])
        v=[evaluate(X,Y,u[:,:,j,0],u[:,:,j,1],h,details=details)for j,h in enumerate(gaps)]
        rows.append({k:np.stack([r[k]for r in v],axis=1)for k in v[0]})
    return mixed(rows)
def arrays(tag,m):
    d,src=stage(tag,m)
    x,r=observations(d,src,0)
    u=np.stack([observations(d,src,g)[1]for g in range(len(GRIDS[tag]))],axis=2)
    assert np.array_equal(u[:,:,0],r)
    return d,x,u
def path_condition(tag,m,k):return CACHE/f'condition_{tag}_{m}_{k}.npz'
def compute(tag,m,k,N=2048):
    dest=path_condition(tag,m,k)
    if dest.exists():return
    d,x,u=arrays(tag,m)
    shifts=GRIDS[tag]
    v=np.repeat(velocity(d['hist'],m)[0],4,axis=0)if k=='diagonal'else None
    start=time.perf_counter()
    obs=batch(x,u,m,shifts,N,k,v,details=True)
    idx=np.arange(4,len(x),61)
    higher=batch(x[idx],u[idx],m,shifts,2*N,k,None if v is None else v[idx])
    diffs={key:abs(obs[key][idx]-higher[key])for key in ('static','x','y','cross')}
    high={key:np.max(diff/(1.+abs(higher[key])))for key,diff in diffs.items()}
    # Refine all histories if the pilot suggests aliases at this resolution.
    if max(high.values())>3.e-5:
        if N>=32768:raise ArithmeticError((k,tag,m,high))
        print('refine',k,tag,m,N,max(high.values()),flush=True)
        return compute(tag,m,k,N*2)
    row=dict(tag=tag,m=m,key=k,N=N,n=len(x),seconds=time.perf_counter()-start,
             width=obs['width'].mean(),width_extra=obs['width_extra'].mean(),
             tail=obs['tail'].max(),**high)
    print(k,tag,m,N,round(row['seconds'],2),round(row['width'],1),round(row['width_extra'],1),
          max(high.values()),flush=True)
    data0={key:a.reshape(len(x)//4,4,*a.shape[1:])for key,a in obs.items()}
    archive(dest,dict(**data0,note=d['note'],grid=shifts))
    write(f'condition_cost_{tag}_{m}_{k}',[row])
def run(k,tags):
    for tag in tags:
        for m in (2,3,4):
            n=(2048 if m==2 else 4096)if k=='ridge'else(4096 if m==2 else 8192)
            compute(tag,m,k,n)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:]or TEST)
