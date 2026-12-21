"""A second, simpler reference. Exact per-cycle sign likelihood on a frozen carrier.

Compute a table of 3^8 phase and scale summaries by deterministic quadrature.
Only the table of sufficient ternary patterns is cached in process memory.
"""
from functools import lru_cache
import numpy as np
from scipy.special import log_ndtr
from numba import njit
from math import sin,cos,exp,log,atan2
import bitref as br

@lru_cache(None)
def moments():
    # Opposite half-period samples have opposite noiseless sine values.
    # For independent Gaussian observation noise only their difference
    # enters the probability of each ordered pair.
    I,w=np.polynomial.legendre.leggauss(5)
    U,v=np.polynomial.legendre.leggauss(8)
    phi=np.arange(128)*(2*np.pi/128)
    r=np.sqrt(1.15+.7*I)
    sig=.089+.071*U
    gain=np.sqrt(2.)*r[:,None]/(4.*sig[None,:])
    g=np.broadcast_to(np.log(gain[:,:,None]),(5,8,128)).ravel()
    mass=np.broadcast_to((w[:,None]*v[None,:])[:,:,None]/(4.*128),(5,8,128)).ravel()
    angle=np.tile(phi,40)
    c=np.exp(g[:,None])*np.cos(angle[:,None]+np.pi*np.arange(8)/8.)
    a=log_ndtr(c);b=log_ndtr(-c)
    c0=(a+b).sum(1)+np.log(mass)
    features=np.column_stack((g,g*g,np.cos(angle),np.sin(angle),g*np.cos(angle),g*np.sin(angle)))
    trits=(np.arange(3**8)[:,None]//(3**np.arange(8)))%3-1
    table=np.zeros((len(trits),5))
    for first in range(0,len(trits),112):
        d=trits[first:first+112]
        lp=d@(a-b).T+c0
        lp-=lp.max(1,keepdims=True)
        np.exp(lp,out=lp)
        lp/=lp.sum(1,keepdims=True)
        m,s,p,q,u,z=(lp@features).T
        r2=p*p+q*q
        phase=np.where(r2>1.e-14,np.arctan2(q,p),0.)
        varg=np.maximum(.02,s-m*m)
        varp=-np.log(np.clip(r2,1.e-8,.99999))
        cross=(z*p-u*q)/np.maximum(r2,1.e-10)
        lim=.9*np.sqrt(varg*varp)
        table[first:first+len(d)]=np.column_stack((m,phase,varg,np.clip(cross,-lim,lim),varp))
    table.flags.writeable=False
    return table

@njit
def _solve(ids,signs,table,eps):
    K=192
    n=len(ids)
    m=np.zeros((n,12),np.complex128)
    u=np.zeros_like(m)
    G=np.zeros((n,24,24))
    sites=np.zeros((K,5));x=np.empty((K,2));cov=np.empty((K,3))
    drift=np.empty((K,5));force=np.empty((K,4))
    ops=np.empty((K,3,3));prec=np.empty((K,3));adj=np.empty((K+1,3))
    ph=np.empty(12);W=np.empty(4)
    m0=np.empty((4,12),np.complex128);u0=np.empty_like(m0);H0=np.empty((4,24,24))
    for i in range(n):
        for t in range(12):
            j=ids[i,t]
            g,p,a,b,c=table[j]
            if t:p=ph[t-1]+atan2(sin(p-ph[t-1]),cos(p-ph[t-1]))
            ph[t]=p
            # Remove the initial log-amplitude Gaussian used in computing
            # the moment site. Ensure that the two-dimensional site is PSD.
            d=a*c-b*b
            w=c/d-1./br._GV
            z=-b/d
            h=a/d
            w=max(z*z/h,w)
            k=16*t+8
            sites[k,0]=w;sites[k,1]=z;sites[k,2]=h
            sites[k,3]=w*g+z*p+(g-br._G0)/br._GV
            sites[k,4]=z*g+h*p
        for k in range(K):
            t=br._clip((k-8.)/16.,0.,11.)
            j=min(10,int(t))
            x[k,0]=br._G0
            x[k,1]=ph[j]*(1.+j-t)+ph[j+1]*(t-j)
        h=eps/32.
        br._transition(x,h,br._SV,br._RINV,drift,force,False)
        br._smooth(sites,ph[0],2.*h,drift,x,cov,adj,ops,prec)
        R,ir=br._radial(x[0,0],cov[0,0],True)
        speed=br._SV
        br._transition(x,h,speed,ir,drift,force,False)
        for j in range(4):
            for k in range(K):drift[k,4]+=2.*h*(br._VX[j]-speed)
            speed=br._VX[j]
            W[j]=log(br._VW[j])+br._smooth(sites,ph[0],2.*h,drift,x,cov,adj,ops,prec)
            br._out(x,cov,adj,force,R,m0[j],u0[j],signs[i],False)
            H0[j].fill(0.)
            br._curvature(ops,force,prec,H0[j])
        peak=W.max();total=0.
        for j in range(4):
            W[j]=exp(W[j]-peak);total+=W[j]
        for j in range(4):
            r=W[j]/total
            for k in range(12):
                m[i,k]+=m0[j,k]*r;u[i,k]+=u0[j,k]*r
            for k in range(24):
                for l in range(24):G[i,k,l]+=H0[j,k,l]*r
    return m,u,G

def estimate_gram(y,eps):
    y=np.asarray(y)
    if not (y.ndim==3 and y.shape[1:]==(12,16) and np.isrealobj(y)
            and np.all((y==1)|(y==-1)) and np.isfinite(eps) and eps>0):
        raise ValueError('Expected signs with shape [N,12,16] and positive epsilon')
    y=y.astype(np.int32)
    signs=y[:,0,0].copy()
    code=1+signs[:,None,None]*((y[:,:,:8]-y[:,:,8:])//2)
    ids=np.ascontiguousarray(code@(3**np.arange(8)))
    return _solve(ids,signs,moments(),float(eps))
