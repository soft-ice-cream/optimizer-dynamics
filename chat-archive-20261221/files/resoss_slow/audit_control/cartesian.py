"""A Cartesian linear surrogate for the original split solver. Reads only training data in training().
No evaluation-set access, no torch or file writes here. All noise path inputs are training-only.
"""
from pathlib import Path
import sys
import numpy as np
PHYS=Path(__file__).resolve().parents[1]/'physics'
if str(PHYS) not in sys.path:sys.path.append(str(PHYS))
from control import GRID,H,W,EPS,attenuation,labels,normals,PLAN,WORK,unit

def whiten(rx,ry,sxx,sxy,syy,s2):
    """Whiten a Gaussian pair with conditional covariance S; scale by sqrt(s2).
    S^{-1/2}=(S+sqrt(det S)I)^{-1} sqrt(tr S+2 sqrt(det S)).
    """
    r=np.sqrt(sxx*syy-sxy*sxy)
    f=np.sqrt(s2/(sxx+syy+2*r))/r
    return ((syy+r)*rx-sxy*ry)*f+1j*((sxx+r)*ry-sxy*rx)*f

def surrogate(par,start,g,noise,steps=32,eps=EPS,*,trajectory=None,grid=GRID):
    """Return surrogate means, coupled samples. Default uses no kappa or nonlinear phase coupling.
    Optional deterministic complex trajectory [n,len(grid),2] includes damping and detuning.
    It must be independent of future random draws given the initial state and parameters.
    """
    n=len(start)
    grid=np.asarray(grid,dtype=int)
    assert grid.ndim==1 and len(grid) and grid[0]>0 and (np.diff(grid)>0).all()
    assert noise.shape==(n,len(grid),2)
    if trajectory is not None:assert trajectory.shape==noise.shape
    dt=eps/steps
    nu=np.column_stack((np.full(n,W/steps),np.full(n,2*W/steps)+dt*par['delta']))
    beta=np.column_stack((par['clock'],2*par['clock']))*np.sqrt(dt)
    d=np.exp(-dt*par['gamma'])
    amp=np.sqrt(par['force']*(1-d*d))
    state=np.zeros_like(start,dtype=complex)
    sxx=np.zeros_like(d);sxy=sxx.copy();syy=sxx.copy();theta=sxx.copy()
    m2=par['sigma']**2
    draws=[];means=[]
    for frame in range(1,1+max(grid)):
        for _ in range(steps):
            u=g.standard_normal((n,4))
            u[par['shared'],3]=u[par['shared'],2]
            x=-amp*np.sin(theta)
            y=-amp*np.cos(theta)
            state.real[:]=d*state.real+x*u[:,:2]
            state.imag[:]=d*state.imag+y*u[:,:2]
            sxx=d*d*sxx+x*x
            sxy=d*d*sxy+x*y
            syy=d*d*syy+y*y
            theta+=nu+beta*u[:,2:]
        if frame not in grid:continue
        rot=np.exp(1j*theta)
        inc=state+noise[:,len(draws)]*rot.conj()
        var=(sxx+syy)*.5+m2
        white=whiten(inc.real,inc.imag,sxx+m2,sxy,syy+m2,var)
        N=frame*steps
        drift=(start*(d**N) if trajectory is None else
               trajectory[:,len(draws)]*np.exp(-1j*N*nu))
        z=(drift+white)*rot
        draws.append(labels(z))
        r1,r2=attenuation(abs(drift)/np.sqrt(var))
        m=unit(drift)*np.exp(1j*N*nu)
        A=m[:,0]**2*r2[:,0]
        B=m[:,1]*r1[:,1]
        E=np.exp(-.5*N*beta[:,1]**2)
        C=B*A.conj()*np.where(par['shared'],1,E**2)
        means.append(np.stack((A*E,B*E,C),axis=-1))
    return np.stack(means,axis=1),np.stack(draws,axis=1)

def training():
    """Generate corrected targets for the 8192 original train trajectories, without writes."""
    _,seed=PLAN['train']
    with np.load(WORK/'hidden_train.npz') as f:par=dict(f)
    z=par.pop('clean')[:,H-1].astype(complex)
    with np.load(WORK/'phys_train.npz') as f:
        raw=labels(f['z'][:,H-1+GRID].astype(complex))
    g,noise=normals(par,seed+1,seed+2,H-1,20)
    mu,draw=surrogate(par,z,g,noise)
    return (raw+mu-draw).astype(np.complex64)
