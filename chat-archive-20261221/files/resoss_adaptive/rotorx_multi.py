"""Four simultaneous transducers; all m-th order coefficients withheld at the query."""
from rotorx_tangent import *
from rotorx_path_nodes import covariance
from scipy.special import softmax,logsumexp
SENSORS=4
MULTI_METHODS=('brown','jitter','last','integrated','speed')
@lru_cache(None)
def sensor_table(h,p):
    z=np.linspace(0.,H,8193)
    d=(H+h)*(H+h+1.-z)
    a=H-p+1
    c=.5*np.sqrt(np.pi)*np.exp(gammaln(a+.5)-gammaln(a))
    coef=c*hyp2f1(.5,1.5-a,2.,z/d)/np.sqrt(d)
    return CubicSpline(z,coef)
def normalize(z):
    r=np.sqrt(np.sum(abs(z)**2,axis=-1,keepdims=True))
    if not np.min(r)>0.:raise ValueError('all-zero sensor history')
    return z/r
def check_inputs(history,ref,m,h):
    if (m not in (2,3,4)or h not in HORIZONS or
            history.shape!=(len(history),4,H,2)or ref.shape!=(len(history),4)):
        raise ValueError('expected four simultaneous transducers')
    if not all(np.iscomplexobj(z)and np.isfinite(z).all()for z in (history,ref)):raise ValueError('finite complex values')
    x=np.concatenate([history[:,:,:,0],ref[:,:,None]],axis=2)
    y=np.concatenate([history[:,:,:,1],np.zeros_like(ref)[:,:,None]],axis=2)
    return normalize(x.astype(complex)),normalize(y.astype(complex))
def matrix_r(v,z):
    cov=v.conj()@v.transpose(0,2,1)
    low=np.linalg.eigvalsh(cov)[:,0]
    if np.min(low)<1.e-11:raise ArithmeticError('rank-deficient sensor matrix')
    u=z.transpose(0,2,1)
    t=np.linalg.solve(cov,z.conj()).transpose(0,2,1)
    return np.sum(u*t,axis=2).real,low
def estimate(ell,sy,grid,h,order,limit=34.):
    n=len(ell)
    values=ell-ell.max(axis=1,keepdims=True)
    idx,j=np.nonzero(values>=-limit)
    w=np.exp(values[idx,j]);tot=np.bincount(idx,weights=w,minlength=n)
    z=sy[idx,:,j]
    f=z*sensor_table(h,order)(abs(z)**2)*grid[j,None]
    steps=np.r_[0,np.flatnonzero(idx[1:]!=idx[:-1])+1]
    result=np.add.reduceat(f*w[:,None],steps,axis=0)/tot[:,None]
    return result
def products(g,d):
    return np.sum(g*d,axis=-1)
def scores(vx,vy,m,phase,t,h,methods):
    n,s,k=vx.shape
    x=vx.reshape(n*s,k);y=vy.reshape(n*s,k)
    rx=raw_terms(x,H+1,h);ry=raw_terms(y,H,h)
    zx,_,dx,ax=rx
    z,r,dy,ay=ry
    lookup=table(h)
    f=lookup(r);fp=lookup(r,1);fpp=lookup(r,2)
    out={'base':phase[:,None]*(z*f).reshape(n,s)}
    tangent=-1j*f[:,None]*y
    tangent[:,-1]+=1j*f*z
    tangent+=(z*fp)[:,None]*ay
    grad_x=((H+1)/dx[:,None]*ax).reshape(n,s,k)
    grad_y=(H/dy[:,None]*ay).reshape(n,s,k)
    A=grad_x.sum(1)
    B=grad_y.sum(1)
    u=tangent.reshape(n,s,k)
    for name in methods:
        if name=='last':
            G=np.zeros((k,k));G[-1,-1]=1.
        else:G=covariance(t,name)
        ex,jx,cx,*_=project(x,H+1,rx,G)
        ey,jy,cy,p2,lap,norm=project(y,H,ry,G)
        lap_f=f*(-z*G[-1,-1]+2.*(y@G[:,-1])-p2)
        lap_f+=2j*fp*(z*(ay@G[:,-1])-dot(y,ay@G))
        lap_f+=z*(fpp*norm+fp*lap)
        trace=((ex-.5*jx)+m*m*(ey-.5*jy)).reshape(n,s).sum(1)
        mx=cx.reshape(n,s,k);my=cy.reshape(n,s,k)
        U=mx.sum(1);V=my.sum(1)
        def add(kind,curvature,how):
            ev=trace+.5*curvature
            ang=.5*m*m*lap_f.reshape(n,s)+m*products(u,how)
            out[kind+'_log']=ev;out[kind+'_direct']=phase[:,None]*ang
        add(name,products(A+m*B,U+m*V),(U+m*V)[:,None])
        if name in ('brown','jitter'):
            add(name+'_sensor',products(grad_x+m*grad_y,mx+m*my).sum(1),mx+m*my)
            add(name+'_band',products(A,U)+m*m*products(B,V),m*V[:,None])
            add(name+'_reverse',products(A-m*B,U-m*V),(-U+m*V)[:,None])
    return out
def expand(x,y,ell,grid,idx,t,m,h,limit,methods):
    n=len(x)
    centered=ell-ell.max(1,keepdims=True)
    i,j=np.nonzero(centered>=-limit)
    w=np.exp(centered[i,j]);tot=np.bincount(i,weights=w,minlength=n)
    weights=w/tot[i]
    pieces=[]
    for part in parts(len(i),2048):
        a,b=i[part],j[part];c=idx[b]
        u=x[a]*grid[b,None,:];v=y[a]*grid[c,None,:]
        pieces.append(scores(u,v,m,grid[c,-1].conj(),t,h,methods))
    values=mixed(pieces)
    steps=np.r_[0,np.flatnonzero(i[1:]!=i[:-1])+1]
    def reduce(z):return np.add.reduceat(z*weights[:,None],steps,axis=0)
    base=reduce(values['base'])
    residual=values['base']-base[i]
    out=dict(base=base,temperature=reduce(residual*centered[i,j,None]),
          active=np.bincount(i,minlength=n),missing=np.maximum(0.,1.-tot/np.exp(centered).sum(axis=1)))
    for name in values:
        if not name.endswith('_log'):continue
        key=name[:-4]
        out[key]=reduce(values[key+'_direct']+residual*values[name][:,None])
    return out
def chunk(x,y,m,t,N,h,limit,methods,prior=None,controls=True,learned=None):
    grid=phases(N,t)
    idx=(np.arange(N)*m)%N
    sx=np.fft.fft(x[:,:,:H],n=N,axis=2)+x[:,:,H,None]*grid[None,None,:,H]
    sy=np.fft.fft(y[:,:,:H],n=N,axis=2)[:,:,idx]
    rx=abs(sx)**2;ry=abs(sy)**2
    LX=-(H+1)*np.log(H+1+h-rx)
    LY=-H*np.log(H+h-ry)
    a=LX.sum(1);b=LY.sum(1);ell=a+b
    extra=0. if prior is None else prior
    out=expand(x,y,ell+extra,grid,idx,t,m,h,limit,methods)
    if not controls:return out
    field=grid[idx,-1].conj()
    def pool(l,p=1):return estimate(l+extra,sy,field,h,p,limit=limit)
    if learned is not None:out['prior']=pool(ell+learned)
    mX,lowX=matrix_r(x,sx)
    mY,lowY=matrix_r(y,sy)
    matrix=-(H+1)*np.log(H+1+h-mX)-H*np.log(H+h-mY)
    out.update(weak=pool(.25*ell),half=pool(.5*ell),strong=pool(2.*ell),
       matrix=pool(matrix,4),only_x=pool(a),only_y=pool(b),
       hybrid=pool(.5*matrix+.5*.25*ell,2),
       lowest=np.minimum(lowX,lowY),consistency=np.abs(pool(ell)-out['base']).max(1))
    return out
def predict(history,ref,m,h,N=4096,limit=34.,ridge=.08,methods=MULTI_METHODS,controls=True,prior=None,batch=12,learned=None):
    x,y=check_inputs(history,ref,m,h)
    def run(a):
        p=None if prior is None else prior[0][prior[1][a]]
        ext=None if learned is None else learned[0][learned[1][a]]
        return chunk(x[a],y[a],m,H-1+h,N,ridge,limit,methods,p,controls,ext)
    out=mixed([run(a)for a in parts(len(x),batch)])
    if not all(np.isfinite(v).all()for v in out.values()):raise ArithmeticError
    return out
def reliable(history,ref,m,h,learned=None):
    out={}
    left=np.arange(len(history))
    for N in (4096,8192,16384):
        weight=None
        if learned is not None:
            from rotorx_prior import bank
            weight=(bank(learned[0],N),learned[1][left])
        step=predict(history[left],ref[left],m,h,N=N,limit=34. if N==4096 else 40.,learned=weight)
        if np.max(step['consistency'])>1.e-9:raise ArithmeticError('mean')
        step['nodes']=np.full(len(left),N)
        for k,v in step.items():
            if k not in out:out[k]=np.empty((len(history),*v.shape[1:]),dtype=v.dtype)
            out[k][left]=v
        defect=abs(step['speed']).max(1)
        left=left[(defect>1.e-5)|(step['missing']>1.e-9)]
        if not len(left):break
    if abs(out['speed']).max()>1.e-4:raise ArithmeticError('refine frequency grid')
    return out
