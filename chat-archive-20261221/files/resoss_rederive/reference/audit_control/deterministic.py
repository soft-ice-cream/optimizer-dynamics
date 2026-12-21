"""Deterministic, unaveraged trajectory for Cartesian control. No RNG or file access."""
import numpy as np
def trajectory(par,start,steps=32,eps=.06,grid=(1,2,4,8)):
    """Zero-noise skeleton of generate.simulate with same kick, drag and free rotation.
    Return [n,len(grid),2] complex states at integer periods in the original coordinates.
    Counts all harmonic potential terms, including nonresonant terms.
    """
    n=len(start)
    grid=np.asarray(grid,dtype=int)
    assert grid.ndim==1 and len(grid) and grid[0]>0 and (np.diff(grid)>0).all()
    q=start.real.astype(np.float64)*np.sqrt(2)
    p=-start.imag.astype(np.float64)*np.sqrt(2)
    dt=eps/steps
    d=np.exp(-2*dt*par['gamma'])
    nu=np.column_stack((np.full(n,2*np.pi/steps),np.full(n,4*np.pi/steps)+dt*par['delta']))
    u,v=np.cos(nu),np.sin(nu)
    k=dt*par['kappa']*.5
    result=[]
    def kick(p,q):
        p[:,0]-=2*k*q[:,0]*q[:,1]
        p[:,1]-=k*q[:,0]**2
    for frame in range(1,1+max(grid)):
        for _ in range(steps):
            kick(p,q)
            p*=d
            q,p=u*q+v*p,u*p-v*q
            kick(p,q)
        if frame in grid:result.append((q-1j*p)/np.sqrt(2))
    return np.stack(result,axis=1)
