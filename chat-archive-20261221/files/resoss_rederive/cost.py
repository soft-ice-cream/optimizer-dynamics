"""Post-hoc timing. The old code path omits diagnostics, the new one reuses orbit prefixes."""
from validate import *
from bridge import F as obsmean
def horizon(p,z,eps,gaps,method='average'):
    if not gaps:return {}
    if method in ('average','undamped'):
        traj=orbit(p,z,eps,grid=gaps,attenuate=method=='average')
    else:
        traj=trajectory(p,z,steps=int(method),eps=eps,grid=gaps)
    ans={}
    for k,h in enumerate(gaps):
        t=h*eps
        v=-np.expm1(-2*p['gamma']*t)*p['force']*.5+p['sigma']**2
        y=obsmean(traj[:,k],np.sqrt(v))
        e=np.exp(-2*p['clock']**2*t)
        y[:,:2]*=e[:,None]
        y[:,2]*=np.where(p['shared'],1.,e**2)
        ans[h]=y
    return ans
def fast(p,seed,anti=True,eps=.06,grid=GRID,method='average',continuation=horizon):
    """Increment to add to the integrated true labels. Same analytical quantities as bridge.py."""
    s=init(p)
    n=len(s)
    cv=np.zeros((n,len(grid),3),complex)
    rng=np.random.default_rng(seed)
    angles=np.exp(1j*p['delta'][:,None]*np.array([0.,eps]))
    linear=angles*np.exp(-p['gamma']*eps)
    for j in range(1,max(grid)+1):
        w,rot,_=cell(p,rng,eps)
        m=skeleton(p,s,eps,'step')
        s=(m/angles+w)*rot
        gaps=tuple(h-j for h in grid if h>j)
        if anti and gaps:
            other=(m/angles-w)*(angles**2*rot.conj())
            plus=continuation(p,s,eps,gaps,method);minus=continuation(p,other,eps,gaps,method)
        for i,h in enumerate(grid):
            r=h-j
            if r<0:continue
            u=moment(p,s,r,eps)
            cv[:,i]+=moment(p,m/linear,r+1,eps)-u
            if anti and r:
                cv[:,i]-=.5*((plus[r]-u)-(minus[r]-moment(p,other,r,eps)))
    return cv
def bench():
    n=4096;seed=771835
    p=gen.setup(n,seed)
    def forward():return F(true_path(p,seed+1,.06),p['sigma'][:,None])
    def base():return fast(p,seed+1,False)
    def add():return fast(p,seed+1)
    s,_,a,_=old_shift(p,seed+1,practical=True)
    err=max(abs(add()-(s-a)).max(),abs(base()-s).max())
    assert err<1.e-11
    def old():return shift(p,init(p),np.random.default_rng(seed+1),np.zeros((n,4,2),complex),stepfn=step)
    forward();old()
    timings=[]
    for i in range(7):
        line={'n':n,'rep':i,'max_error':err}
        for f in [forward,base,add,old][::1-2*(i%2)]:
            t=time.perf_counter()
            f()
            line[f.__name__]=time.perf_counter()-t
        timings.append(line)
    save('cost',timings)
    print({k:np.median([a[k] for a in timings]) for k in timings[0]})
if __name__=='__main__':bench()
