"""Directional clock derivatives at fixed period boundaries and observations.

The clock argument is the standard normal driver c, not its physical angle.
This module differentiates in the +direction orientation. The prior density
of the clock driver and the outer change-of-variables sign are NOT included.
There are no differenced trajectories in the production calculation.
"""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import numpy as np
from numba import njit
from math import exp, expm1, cos, sin, pi, sqrt

S = 32


@njit
def _reverse(q0,p0,g,b,sig,eta,err,phase,coef,coefmat,z):
    """Rows of the heat-to-observation map and two exact directional derivatives."""
    for i in range(4):
        x = 1. if i == 0 else 0.
        y = 1. if i == 1 else 0.
        dx = dy = ddx = ddy = 0.
        residual = sig*err[i-2] if i >= 2 else 0.
        for j in range(S-1,-1,-1):
            c,s,w = phase[j,0],phase[j,1],phase[j,2]
            u,v = c*x-s*y, s*x+c*y
            a,h = c*dx-s*dy, s*dx+c*dy
            du,dv = a-w*v, h+w*u
            ddu = c*ddx-s*ddy-2*w*h-w*w*u
            ddv = s*ddx+c*ddy+2*w*a-w*w*v
            coefmat[i,j,0] = b*v
            coefmat[i,j,1] = b*dv
            coefmat[i,j,2] = b*ddv
            residual += b*v*eta[j]
            x,y = u+(coef[i-2,j] if i >= 2 else 0.), g*v
            dx,dy = du,g*dv
            ddx,ddy = ddu,g*ddv
        # B is held fixed. B-m at the base point is obtained from the
        # simulated innovations, but only -m' and -m'' may enter its jets.
        z[i,0] = residual
        z[i,1] = -dx*q0-dy*p0
        z[i,2] = -ddx*q0-ddy*p0


@njit
def _whiten(sigma,A,L,z):
    """Second-order Cholesky jets for likelihood, first-order for thermal projection."""
    for i in range(4):
        for k in range(i+1):
            v = sigma*sigma if i == k and i >= 2 else 0.
            d = h = 0.
            for j in range(S):
                x,dx,hx = A[i,j,0],A[i,j,1],A[i,j,2]
                y,dy,hy = A[k,j,0],A[k,j,1],A[k,j,2]
                v += x*y
                d += dx*y+x*dy
                h += hx*y+2.*dx*dy+x*hy
            for j in range(k):
                x,dx,hx = L[i,j,0],L[i,j,1],L[i,j,2]
                y,dy,hy = L[k,j,0],L[k,j,1],L[k,j,2]
                v -= x*y
                d -= dx*y+x*dy
                h -= hx*y+2.*dx*dy+x*hy
            if i == k:
                if not v > 0.:
                    raise ArithmeticError("Degenerate endpoint and observation constraints")
                u = sqrt(v)
                du = .5*d/u
                hu = .5*(h-2.*du*du)/u
            else:
                a,da,ha = L[k,k,0],L[k,k,1],L[k,k,2]
                u = v/a
                du = (d-u*da)/a
                hu = (h-u*ha-2.*du*da)/a
            L[i,k,0],L[i,k,1],L[i,k,2] = u,du,hu
    first = second = 0.
    for i in range(4):
        for k in range(i):
            v,d,h = L[i,k,0],L[i,k,1],L[i,k,2]
            z[i,0] -= v*z[k,0]
            z[i,1] -= v*z[k,1]+d*z[k,0]
            z[i,2] -= v*z[k,2]+2.*d*z[k,1]+h*z[k,0]
            for j in range(S):
                A[i,j,0] -= v*A[k,j,0]
                A[i,j,1] -= v*A[k,j,1]+d*A[k,j,0]
        v,d,h = L[i,i,0],L[i,i,1],L[i,i,2]
        z[i,0] /= v
        z[i,1] = (z[i,1]-d*z[i,0])/v
        z[i,2] = (z[i,2]-2.*d*z[i,1]-h*z[i,0])/v
        for j in range(S):
            A[i,j,0] /= v
            A[i,j,1] = (A[i,j,1]-d*A[i,j,0])/v
        first -= z[i,0]*z[i,1]+d/v
        second -= z[i,1]**2+z[i,0]*z[i,2]+h/v-(d/v)**2
    return first,second


@njit
def _forward(q0,p0,g,b,eta,phase,A,z,state,out):
    """Differentiate Gaussian posterior means, variance, and Cov(q,xi)."""
    q,p = q0,p0
    x,y = q0,p0
    dx = dy = 0.
    xx = xy = yy = 0.
    dxx = dxy = dyy = 0.
    state.fill(0.)
    for j in range(S):
        c,s,w = phase[j,0],phase[j,1],phase[j,2]
        v,dv = xx,dxx
        u = du = cv = dcv = 0.
        for k in range(4):
            a,da = A[k,j,0],A[k,j,1]
            r,t,dr,dt = state[k,0],state[k,1],state[k,2],state[k,3]
            u += a*z[k,0]
            du += da*z[k,0]+a*z[k,1]
            v -= r*r
            dv -= 2.*r*dr
            cv -= r*a
            dcv -= dr*a+r*da
            t = g*t+b*a
            dt = g*dt+b*da
            r,t = c*r+s*t,c*t-s*r
            state[k,0],state[k,1] = r,t
            state[k,2],state[k,3] = c*dr+s*dt+w*t,c*dt-s*dr-w*r
        out[j,0],out[j,1],out[j,2],out[j,3] = x,u,v,cv
        out[j,4],out[j,5],out[j,6],out[j,7] = dx,du,dv,dcv
        # Advance the actual base trajectory only to establish the next fixed
        # start. It has no derivative in the next period's conditional density.
        p = g*p+b*eta[j]
        q,p = c*q+s*p,c*p-s*q
        y = g*y+b*u
        dy = g*dy+b*du
        x,y = c*x+s*y,c*y-s*x
        dx,dy = c*dx+s*dy+w*y,c*dy-s*dx-w*x
        xy *= g
        dxy *= g
        yy = yy*g*g+b*b
        dyy *= g*g
        l,r,f = c*c,s*s,c*s
        xx,xy,yy = l*xx+2*f*xy+r*yy,f*(yy-xx)+(l-r)*xy,r*xx-2*f*xy+l*yy
        dxx,dxy,dyy = (l*dxx+2*f*dxy+r*dyy+2*w*xy,
                       f*(dyy-dxx)+(l-r)*dxy+w*(yy-xx),
                       r*dxx-2*f*dxy+l*dyy-2*w*xy)
    return q,p


@njit
def _score(m,posterior,weight,start):
    value = 0.
    for j in range(S):
        q,u,v,r = posterior[0,j,0],posterior[0,j,1],posterior[0,j,2],posterior[0,j,3]
        dq,du,dv,dr = posterior[0,j,4],posterior[0,j,5],posterior[0,j,6],posterior[0,j,7]
        if m == 1:
            a, da = u,du
            d, dd = q,dq
        elif m == 2:
            a,da = u*q+r,du*q+u*dq+dr
            d,dd = q*q+v,2.*q*dq+dv
        else:
            a = u*(q*q+v)+2.*q*r
            da = du*(q*q+v)+u*(2.*q*dq+dv)+2.*(dq*r+q*dr)
            d,dd = q*(q*q+3*v),3.*(dq*(q*q+v)+q*dv)
        low = m*weight[0]*(da*posterior[1,j,0]+a*posterior[1,j,4])
        high = weight[1]*(dd*posterior[1,j,1]+d*posterior[1,j,5])
        value += (.5 if start and j == 0 else 1.)*(low+high)
    return value


@njit
def _kernel(q0,p0,F,gamma,delta,nu,sigma,thermal,clock,error,m,direction,tau):
    n,K = clock.shape[:2]
    h = tau/(K*S)
    result = np.empty((n,K,3))
    phase = np.empty((S,3))
    quad = np.zeros((2,2,S))
    A = np.empty((4,S,3))
    L = np.empty((4,4,3))
    z = np.empty((4,3))
    state = np.empty((4,4))
    post = np.empty((2,S,8))
    q,p = np.empty(2),np.empty(2)
    g,b = np.empty(2),np.empty(2)
    offset,stoch,wt = np.empty(2),np.empty(2),np.empty(2)
    for l in range(2):
        for j in range(0,S,2):
            f = 2*pi*(1 if l == 0 else m)*j/S
            quad[l,0,j] = 2.*sqrt(2.)/S*cos(f)
            quad[l,1,j] = -2.*sqrt(2.)/S*sin(f)
    for i in range(n):
        for l in range(2):
            q[l],p[l] = q0[i,l],p0[i,l]
            g[l] = exp(-2.*gamma[i,l]*h)
            b[l] = sqrt(-F[i,l]*expm1(-4.*gamma[i,l]*h))
            wt[l] = -h*g[l]/b[l]
            offset[l] = 2*pi*(1 if l == 0 else m)/S+h*delta[i,l]
            stoch[l] = sqrt(h)*nu[i,l]
        for k in range(K):
            d1 = d2 = 0.
            for l in range(2):
                for j in range(S):
                    f = offset[l]+stoch[l]*clock[i,k,l,j]
                    phase[j,0],phase[j,1] = cos(f),sin(f)
                    phase[j,2] = stoch[l]*direction[i,k,l,j]
                _reverse(q[l],p[l],g[l],b[l],sigma[i,l],thermal[i,k,l],error[i,k,l],phase,quad[l],A,z)
                u,v = _whiten(sigma[i,l],A,L,z)
                d1 += u
                d2 += v
                q[l],p[l] = _forward(q[l],p[l],g[l],b[l],thermal[i,k,l],phase,A,z,state,post[l])
            result[i,k,0],result[i,k,1] = d1,d2
            result[i,k,2] = _score(m,post,wt,k == 0)
    return result


def directional(data, m, direction, tau=.72):
    """Return d_v log p0(B|c), d_v² log p0(B|c), d_v E[H_k|B,c] as [n,K,3].

    data follows period_core.draws, with a clock array [n,K,2,32].
    B includes start (fixed), end q,p and the measured demodulation per mode.
    Each period holds both boundaries and its two complex readings fixed.
    Shared clocks require equal directions on both modes. The direction is
    applied to the standard Gaussian clock source, before sqrt(h)*nu.
    """
    if len(data) != 10 or m not in (1,2,3) or not np.isfinite(tau) or tau <= 0:
        raise ValueError("Expected a valid two-mode data tuple, m in {1,2,3}, tau>0")
    args = tuple(np.ascontiguousarray(x,dtype=float) for x in data)
    clock = args[8]
    if clock.ndim != 4:
        raise ValueError("Expected clocks of shape (n,K,2,32)")
    n,K = clock.shape[:2]
    shapes = [(n,2)]*7+[(n,K,2,S)]*2+[(n,K,2,2)]
    if min(n,K)<1 or any(x.shape != shape or not np.isfinite(x).all()
                         for x,shape in zip(args,shapes)):
        raise ValueError("Incompatible or nonfinite simulation inputs")
    if min(args[k].min() for k in (2,3,6)) <= 0:
        raise ValueError("Positive thermal variance, damping and sensor std required")
    v = np.ascontiguousarray(direction,dtype=float)
    if v.shape != clock.shape or not np.isfinite(v).all():
        raise ValueError("The direction must be finite with the shape of the clock array")
    shared = np.all(clock[:,:,0,:] == clock[:,:,1,:],axis=(1,2))
    if np.any((v[:,:,0,:] != v[:,:,1,:]) & shared[:,None,None]):
        raise ValueError("Shared clock drivers require identical directions on both modes")
    result = _kernel(*args,int(m),v,float(tau))
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite fixed-observation directional derivative")
    return result
