"""Unbiased, one-period innovation control. Can optionally use TRAINING simulator states.
Operates only on paired simulated trajectories and random streams.
"""
import numpy as np
try:
    from .cartesian import whiten,GRID,H,PLAN,W,EPS,WORK,attenuation,labels,normals
    from .deterministic import trajectory
except ImportError:
    from cartesian import whiten,GRID,H,PLAN,W,EPS,WORK,attenuation,labels,normals
    from deterministic import trajectory

def shift(par,path,g,noise,steps=32,eps=EPS,grid=GRID,sksteps=0,stepfn=None):
    """Return a complex array to ADD to the observed raw labels.
    path [n,2] is the single start. Following periods use the previous approximate draw.
    Optional path [n,1+max(grid),2] gives full states at integer times, including time 0.
    Optional sksteps > 0 replaces the local mean with a deterministic unaveraged trajectory.
    stepfn(par,start,eps) can supply a different deterministic skeleton of shape [n,2].
    """
    n=len(path)
    grid=np.asarray(grid,dtype=int)
    assert grid.ndim==1 and len(grid)>0 and grid[0]>0 and (np.diff(grid)>0).all()
    assert noise.shape==(n,len(grid),2) and path.shape in ((n,2),(n,1+max(grid),2))
    assert not (sksteps and stepfn)
    dt=eps/steps
    nu=np.column_stack((np.full(n,W/steps),np.full(n,2*W/steps)+dt*par['delta']))
    beta=np.column_stack((par['clock'],2*par['clock']))*np.sqrt(dt)
    d=np.exp(-dt*par['gamma'])
    d2=d*d
    amp=np.sqrt(par['force']*(1-d2))
    rot0=np.exp(1j*steps*nu)
    mean=d**steps*rot0
    m2=par['sigma']**2
    clock=np.exp(-.5*steps*beta[:,1]**2)
    relative=np.where(par['shared'],1.,clock*clock)
    def expect(start,h):
        var=par['force']*(1-d2**(steps*h))*.5+m2
        z=start*mean**h
        r1,r2=attenuation(abs(z)/np.sqrt(var))
        ph=z/np.where(abs(z)>0,abs(z),1.)
        A=ph[:,0]**2*r2[:,0]
        B=ph[:,1]*r1[:,1]
        E=clock**h
        return np.stack((A*E,B*E,B*A.conj()*relative**h),axis=-1)
    shift=np.zeros((n,len(grid),3),complex)
    next_=path if path.ndim==2 else None
    for j in range(max(grid)):
        s=np.zeros((6,n,2))
        rx,ry,sxx,sxy,syy,theta=s
        for _ in range(steps):
            u=g.standard_normal((n,4))
            u[par['shared'],3]=u[par['shared'],2]
            x=-amp*np.sin(theta)
            y=-amp*np.cos(theta)
            rx=d*rx+x*u[:,:2]
            ry=d*ry+y*u[:,:2]
            sxx=d2*sxx+x*x
            sxy=d2*sxy+x*y
            syy=d2*syy+y*y
            theta+=nu+beta*u[:,2:]
        var=(sxx+syy)*.5
        w=whiten(rx,ry,sxx,sxy,syy,var)
        start=path[:,j] if path.ndim==3 else next_
        if sksteps:
            sk=trajectory(par,start,steps=sksteps,eps=eps,grid=(1,))[:,0]
            start=sk/mean
        elif stepfn is not None:
            start=stepfn(par,start,eps)/mean
        next_=(start*d**steps+w)*np.exp(1j*theta)
        for k,h in enumerate(grid):
            left=h-j
            if left<=0:continue
            draw=(labels(next_+noise[:,k]) if left==1 else expect(next_,left-1))
            shift[:,k]+=expect(start,left)-draw
    assert np.isfinite(shift).all()
    return shift

def training(sksteps=None,privileged=False,stepfn=None):
    """Train-only labels for linear and deterministic skeleton controls."""
    _,seed=PLAN['train']
    with np.load(WORK/'hidden_train.npz') as f:par=dict(f)
    state=par.pop('clean')
    path=(state[:,H-1:] if privileged else state[:,H-1]).astype(complex)
    if sksteps is None:sksteps=8 if stepfn is None else 0
    with np.load(WORK/'phys_train.npz') as f:
        raw=labels(f['z'][:,H-1+GRID].astype(complex))
    g,noise=normals(par,seed+1,seed+2,H-1,20)
    return (raw+shift(par,path,g,noise,sksteps=sksteps,stepfn=stepfn)).astype(np.complex64)
