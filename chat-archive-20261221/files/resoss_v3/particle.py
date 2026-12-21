"""Bootstrap particle filter. Systematic resampling, exact driving covariance."""
from track import initialize, INIT, GRID
from data import N, WORK, OUT, SIZES, REGIMES, TAU, load
from math import cos,sin,exp,sqrt
from time import monotonic
import numpy as np
import numba as nb
import json

@nb.njit(cache=True,parallel=True)
def pf(x,h,start,band,sig,rho,M,seed):
    result=np.empty(len(x),dtype=np.complex128)
    for i in nb.prange(len(x)):
        np.random.seed(seed+i)
        U=np.empty((M,3))
        V=np.empty_like(U)
        for p in range(M):
            U[p,0]=start[i,0]+sqrt(.10)*np.random.randn()
            U[p,1]=start[i,1]+sqrt(.18)*np.random.randn()
            U[p,2]=start[i,2]+.01*np.random.randn()
        wt=np.full(M,1./M)
        for j in range(INIT,N+h[i]):
            sw=0.
            sq=0.
            for p in range(M):
                dw=TAU*sig*np.random.randn()
                dc=U[p,2]+.5*dw+TAU*sig/sqrt(12)*np.random.randn()
                z=np.random.randn()
                a=U[p,0]+dc+.04*z
                b=U[p,1]+2*dc+.08*(rho*z+sqrt(1-rho*rho)*np.random.randn())
                U[p,0]=a
                U[p,1]=b
                U[p,2]+=dw
                obs=(cos(a) if j<N or band==2 else 0.)+(cos(b) if j<N or band==1 else 0.)
                wt[p]*=exp(-.5*(x[i,j]-obs)**2)
                sw+=wt[p]
                sq+=wt[p]**2
            if sw*sw<.5*M*sq and j<N+h[i]-1:
                t=np.random.random()*sw/M
                c=wt[0]
                k=0
                for p in range(M):
                    while c<t and k<M-1:
                        k+=1
                        c+=wt[k]
                    V[p,0]=U[k,0]
                    V[p,1]=U[k,1]
                    V[p,2]=U[k,2]
                    t+=sw/M
                # Do not overwrite weights before finishing the CDF traversal.
                for p in range(M):
                    wt[p]=1./M
                U,V=V,U
            else:
                for p in range(M): wt[p]/=sw
        y=0.j
        for p in range(M):
            theta=U[p,band-1]
            y+=wt[p]*complex(cos(theta),sin(theta))
        result[i]=y
    return result

if __name__=='__main__':
    for band in (1,2):
        # Small fixed balanced panel for selecting q and rho, no test labels.
        d=load(band,'val')
        keep=np.arange(len(d['x']))%SIZES['val']<48
        x,h,y=[d[k][keep] for k in ('x','h','y')]
        prior=initialize(x)
        t=monotonic()
        losses=[]
        for s,r in GRID:
            z=pf(x,h,prior,band,s,r,256,37000+1000*band)
            losses.append(float(np.mean(abs(z-y)**2)))
        s,r=GRID[np.argmin(losses)]
        (OUT/f'particle_{band}.json').write_text(json.dumps(dict(sig=s,rho=r,loss=losses),indent=2))
        print('val',band,s,r,round(monotonic()-t,2),flush=True)
        d=load(band,'test')
        x,h,y=[d[k] for k in ('x','h','y')]
        prior=initialize(x)
        t=monotonic()
        z=pf(x,h,prior,band,s,r,256,72000+10000*band)
        assert np.isfinite(z).all()
        np.savez(WORK/f'pf_{band}.npz',PF256=z)
        print('test',band,round(monotonic()-t,2),np.mean(abs(z-y)**2),flush=True)
        keep=np.arange(len(x))%SIZES['test']<192
        z=pf(x[keep],h[keep],prior[keep],band,s,r,1024,155000+10000*band)
        np.savez(WORK/f'pf_large_{band}.npz',PF1024=z,keep=keep)
        print('large',band,np.mean(abs(z-y[keep])**2),flush=True)
