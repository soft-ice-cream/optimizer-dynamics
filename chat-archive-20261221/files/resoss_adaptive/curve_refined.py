"""Higher-order interpolation when the co-rotating moments are smooth.
All modes reproduce constants and preserve a positive Cholesky factor.
"""
from curve_serve import *
from functools import lru_cache
from scipy.interpolate import CubicSpline

@lru_cache(maxsize=256)
def weights_interp(m,kind):
    # Coordinates in standard deviations. Only depends on the grid.
    u=np.linspace(-9.,9.,321)
    p=np.linspace(-4.5,4.5,m)
    if kind=='cubic':return indices(p,u)
    x=np.clip(u,p[0],p[-1])
    if kind=='spline':
        w=CubicSpline(p,np.eye(m))(x)
        # Truncate exponentially small cardinal weights, then enforce constants.
        n=min(30,m)
        j=np.argsort(abs(w),axis=1)[:,::-1][:,:n].copy()
        a=np.take_along_axis(w,j,axis=1)
        a/=a.sum(1,keepdims=True)
    else:
        k=min(int(kind),m-1)
        j=np.zeros((len(x),k),int);a=np.zeros((len(x),k))
        for ix,q in enumerate(x):
            pos=np.searchsorted(p,q,side='right')
            # On the outer intervals use one-sided cubic interpolation.
            count=min(k,max(4,2*min(pos,m-pos)))
            j0=np.arange(count)+np.clip(pos-count//2,0,m-count)
            delta=p[j0,None]-p[j0]
            np.fill_diagonal(delta,1.)
            h=np.broadcast_to(q-p[j0],delta.shape).copy()
            np.fill_diagonal(h,1.)
            j[ix,:count]=j0
            a[ix,:count]=(h/delta).prod(1)
    assert abs(a.sum(1)-1.).max()<1.e-9 and abs(a).max()<6.
    assert abs((a*p[j]).sum(1)-x).max()<1.e-8
    return j,a

def high(F,d,Y,kind='12'):
    from gate_curve import _integrate
    u,lp=categories(d)
    if len(u)!=321:raise ValueError('Nonzero clock required')
    j,a=weights_interp(F.shape[1],kind)
    x=_integrate(np.ascontiguousarray(F),j,a,phase_rotation(u,d,False),lp,Y,MULT,CUBIC)
    if not np.isfinite(x).all():raise ArithmeticError('nonfinite')
    return x

def difficult(F,p,d):
    # Detect crossing of the bounded-force threshold and high angular curvature.
    pos=F[:,:,:4].reshape(len(F),len(p),2,2)
    peak=np.sqrt(2.*np.sum(pos**2,3)).max((1,2))
    v=(F[:,:,18:]**2)@MULT/6.
    b=np.sum(F[:,:,4:8]**2,2)
    c=curvature(F,p,d)
    g=np.column_stack([peak,np.minimum(peak,8.),v.max(1),b.max(1),
       np.max(abs(np.diff(np.log1p(v),axis=1)),axis=1),
       np.max(abs(np.diff(np.log1p(b),axis=1)),axis=1),
       v[:,len(p)//2],b[:,len(p)//2]])
    return np.column_stack((c,g))
def path2(k,r):
    return ROOT/'curve_refined'/f'{k}_{r:02d}.npz'
def trial(k,r,dev):
    f=path2(k,r)
    if f.exists():return
    d=DESIGN[k]
    m=load(testpath(k,r)if dev else samplepath(k,r))
    s=source(k,r)
    assert int(m['seed'])==s
    n=HOLD if dev else FRESH
    z,t=conditions(n,s+15000)
    a=slice(0,BATCH)if dev else slice(BATCH,2*BATCH)
    z,t=z[a],t[a]
    y=m['Y'][a];x=m['b']['X'][a]
    assert abs(x[:,12:16]-stack(z)).max()<1.e-9
    w=physics_prior(x)
    score=lambda v:guarded(physics_log(v,w)[:,None],y)[:,0]
    ref=score(m['b']['local'][a])
    p=categories(d)[0][80:241]
    v=encode_many(z,t,d,p)
    g=difficult(v[:,::16],p[::16],d)
    error=[];alt=[]
    for a0 in [16,8,4,2,1]:
        block=v[:,::a0]
        err=score(high(block,d,y))-ref
        error.append(err)
        if a0==8:
            for mode in ('cubic','8','16','spline'):
                alt.append(score(high(block,d,y,mode))-ref)
    if dev:
        o=load(pathcurve(k,r))
        assert np.max(abs(o['error'][:BATCH,1]-alt[0]))<1.e-8
    u=dict(group=k,r=r,seed=s,X=x,C=g,ref=ref,error=np.column_stack(error),
           alt=np.column_stack(alt),sat=m['peak'][a])
    if not dev:
        u['old']=np.column_stack([score(high(v[:,::step],d,y,'cubic'))-ref for step in (16,8,4,2,1)])
        assert abs(u['old'][:,1]-u['alt'][:,0]).max()<1.e-9
    dump(f,u)
def run(what,worker,total):
    if what=='dev':keys=TRAIN_KEYS;reps=6
    elif what=='test':keys=EXAM;reps=20
    else:raise ValueError(what)
    t=time.perf_counter()
    for i,(k,r)in enumerate((k,r)for r in range(reps)for k in keys):
        if i%total==worker:
            trial(k,r,what=='dev')
            print(k,r,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
