"""Finite-mixture quadratic posterior on [-1,1]^2.

Integrate y analytically when possible, leaving one smooth integral for x.
All densities are relative to the uniform probability distribution on the square.
"""
from common import *
from period_core import njit
from posterior_gate import AMP
from ends_geo_spectral import _logint
from math import log,exp,sqrt
from functools import lru_cache
from scipy.special import roots_legendre,logsumexp,softmax
from duo_moments import poly,grid

@lru_cache(None)
def basis(n):
    x,w=roots_legendre(n)
    return x,np.log(w*.5)
@njit
def direct(s,h,x,w):
    best=-1.e300;z=u=v=0.
    for j in range(len(x)):
        a=x[j];q=a*(s-.5*h*a)+w[j]
        if q>best:
            b=exp(best-q);best=q;z*=b;u*=b;v*=b
        b=exp(q-best)
        z+=b;u+=a*b;v+=a*a*b
    return best+log(z),u/z,v/z
@njit
def moments(s,h,x,w):
    if h<.04 or h<1.e-3*abs(s):return direct(s,h,x,w)
    z=_logint(s,h,1.)
    e=.5*exp(s-.5*h-z);a=.5*exp(-s-.5*h-z)
    m=(s+a-e)/h
    v=(1.+s*m-e-a)/h
    if m*m>v+1.e-8 or v>1.+1.e-8:raise ArithmeticError('Invalid moment')
    return z,m,v
@njit
def solve(z,xy,dx,gw,dy,wt):
    # Output log score, two means, Pr(t2>t1), the five moments and log Z.
    n,M=z.shape[:2]
    o=np.zeros((n,10))
    for i in range(n):
        x=xy[i,0];y=xy[i,1]
        peak=fpeak=-1.e300
        norm=sy=sx=sxx=syy=sxy=prob=val=0.
        for j in range(M):
            r=z[i,j];L,a,b,A,B,C=r[0],r[1],r[2],r[3],r[4],r[5]
            l=L+x*(a-.5*A*x)+y*(b-.5*C*y-B*x)
            if l>fpeak:
                val*=exp(fpeak-l);fpeak=l
            val+=exp(l-fpeak)
            for k in range(len(dx)):
                u=dx[k];s=b-B*u
                e,m,v=moments(s,C,dy,wt)
                f=L+gw[k]+u*(a-.5*A*u)+e
                c=.5*(1.-u);h=1.-c
                # log integral on y>=x with the original density dy/2.
                if C>=0.:
                    zz=_logint(s-C*h,C,c)
                else:
                    zz=direct(c*(s-C*h),C*c*c,dy,wt)[0]
                pp=exp(min(0.,log(c)+h*(s-.5*C*h)+zz-e))
                if f>peak:
                    g=exp(peak-f);peak=f
                    norm*=g;sy*=g;sx*=g;sxx*=g;syy*=g;sxy*=g;prob*=g
                g=exp(f-peak)
                norm+=g;sx+=u*g;sy+=m*g;sxx+=u*u*g;syy+=v*g;sxy+=u*m*g
                prob+=pp*g
        q=o[i]
        q[9]=peak+log(norm);q[0]=fpeak+log(val)-q[9]
        q[4]=sx/norm;q[5]=sy/norm
        q[1]=AMP*q[4];q[2]=AMP*q[5];q[3]=prob/norm
        q[6]=1.5*sxx/norm-.5;q[7]=sxy/norm;q[8]=1.5*syy/norm-.5
    return o

def prepare(z,limit=0.):
    r=np.ascontiguousarray(z[:,:,:6]).copy()
    if limit>0.:
        top=.5*(r[:,:,3]+r[:,:,5]+np.sqrt((r[:,:,3]-r[:,:,5])**2+4.*r[:,:,4]**2))
        scale=np.maximum(top,abs(r[:,:,1:3]).max(-1))
        r[:,:,1:]*=(limit/np.maximum(limit,scale))[:,:,None]
    r[:,:,0]-=r[:,:,0].max(1,keepdims=True)
    return r
def tilt(z,b):
    if b is None:return z
    a=z.copy()
    a[:,:,0]-=.5*(b[:,2]+b[:,4])[:,None]
    a[:,:,1:3]+=b[:,None,:2]
    a[:,:,3:6]-=b[:,None,2:]*np.array([3.,1.,3.])
    return a
def batches(z,n,scale=1.):
    # Absolute scales cover tilted posteriors with negative curvature.
    r=np.max(abs(z[:,:,1:6]),axis=(1,2))
    k=np.ceil(np.sqrt(scale*np.maximum(r,1.))*4./n)
    lev=np.maximum(1,k.astype(int))*n
    for u in np.unique(lev):yield int(u),np.flatnonzero(lev==u)
def posterior(z,t=None,b=None,n=18,limit=0.,refine=1.):
    p=tilt(prepare(z,limit),b)
    x=t/AMP if t is not None else np.zeros((len(z),2))
    v=np.empty((len(z),10))
    for a,j in batches(p,n,refine):
        v[j]=solve(p[j],x[j],*basis(a),*basis(max(24,a)))
    if t is None:v[:,0]=0.
    if not np.isfinite(v).all() or abs(v[:,4:9]).max()>1.+1.e-7:raise ArithmeticError('Invalid integration')
    return v
def logdensity(z,t):
    if t.ndim==2:
        x,y=t.T
        q=z[:,:,0]+x[:,None]*(z[:,:,1]-.5*z[:,:,3]*x[:,None])+y[:,None]*(z[:,:,2]-.5*z[:,:,5]*y[:,None]-z[:,:,4]*x[:,None])
        return logsumexp(q,axis=1)
    r=z.transpose(2,0,1)[:6];x=t[...,0];y=t[...,1]
    return logsumexp(r[0][:,:,None]+x*(r[1][:,:,None]-.5*r[3][:,:,None]*x)
            +y*(r[2][:,:,None]-.5*r[5][:,:,None]*y-r[4][:,:,None]*x),axis=1)
def truth(z,t,b=None,n=48,limit=0.):
    p=tilt(prepare(z,limit),b)
    Q=logdensity(p,t/AMP)
    v=np.empty((len(z),10))
    for a,j in batches(p,n,2.):
        x,w=grid(a,True)
        for k in range(0,len(j),32):
            g=j[k:k+32]
            lp=logdensity(p[g],x[None,None])+np.log(w)
            mass=logsumexp(lp,1);f=softmax(lp,axis=1)
            v[g]=np.column_stack([Q[g]-mass,AMP*(f@x),f[:,:len(w)//2].sum(1),f@poly(x),mass])
    return v
def check():
    from gainlocal import equation
    from period_core import draws
    from duo_physics import labels
    out=[]
    for m in (1,2,3):
        for K,la in ((12,.36),(12,8.64),(48,1.)):
            s=3382000000+100000*m+K*20+int(la*10)
            rng=np.random.default_rng(s+1000)
            t=rng.uniform(-AMP,AMP,(90,2))
            d=draws(len(t),K,m,s)
            y=labels(d,m,t,la/K,fast=True)[0]
            z=equation(y,m,la/K)
            for u in range(2):
                b=None if not u else rng.normal(0.,.65,(len(t),5))
                v=posterior(z,t,b,n=18)
                q=truth(z,t,b)
                e=abs(v-q)
                out.append(dict(m=m,K=K,la=la,u=u,log=e[:,0].max(),moment=e[:,4:9].max(),prob=e[:,3].max(),
                                normal=e[:,9].max(),refine=abs(posterior(z,t,b,n=36)-v).max()))
    big={k:max(p[k]for p in out)for k in ('log','moment','prob','normal','refine')}
    print(big)
    assert max(big.values())<1.e-6
    save('gainlocal_integral_check',out)
if __name__=='__main__':check()
