"""Matched mean-age filters. See BEAT_PLAN.md before looking at the outputs."""
from itertools import product
import math
import numpy as np
from phase2.audit import save

H = np.array([[3.,-math.sqrt(2)],[-math.sqrt(2),6.]])
V0 = np.array([1.,9.])
S0 = np.array([.5,.25])
NOISE = np.array([.25,7.5])
W = np.array([1.,math.sqrt(2)])
U = np.array([[1.,-1.],[1.,1.]])/math.sqrt(2)
E0 = np.array([.25,.25])
NAMES = ("base","slow","quarter","one","four")
KAPPA = np.array([np.inf,0.,.25,1.,4.])


def phase_grid(n):
    phase = 2*np.pi*np.arange(n)/n
    return np.array(list(product(phase,repeat=2)))


def initial(phi):
    q = (np.sqrt(2*E0)*np.cos(phi)/W@U.T)*np.sqrt(S0)
    p = (-np.sqrt(2*E0)*np.sin(phi)@U.T)/np.sqrt(S0)
    return q, p


def history(phi, kappa):
    # Integrate exp(-u) (H q(phi-w*u/kappa))^2 du by Gaussian quadrature.
    # This calculation uses the time history, with no analytic filter gain.
    pts, weights = np.polynomial.legendre.leggauss(12)
    z = np.zeros_like(phi)
    for j in range(80):
        t = .5*j+.25*(pts+1)
        q, _ = initial(phi[None,:,:]-W*t[:,None,None]/kappa)
        z += np.einsum("t,tpi->pi", .25*weights*np.exp(-t),(q@H)**2)
    return z+NOISE


def response_gain(k, x):
    return 1. if np.isinf(k) else k*k/(k*k+x*x)


def coupling(k, w, E, B):
    i, j = np.array([0,1]), np.array([1,0])
    own = .5*np.diag(B)*w*w*E*E*response_gain(k,2*w)
    lo = response_gain(k,w[0]-w[1])
    hi = response_gain(k,w[0]+w[1])
    f = ((w[j]+w[i])*lo+(w[j]-w[i])*hi)/(2*w[j])
    pair = 4*B[i,j]*w[i]**2*w[j]**2*E[i]*E[j]/(w[j]**2-w[i]**2)
    return own+pair*f


def modal(x,y,v):
    S = 1/(np.sqrt(v)+1)
    t = np.sqrt(S)
    eig, u = np.linalg.eigh((H*t[..., :, None])*t[...,None,:])
    P = np.einsum("...ij,...i->...j",u,t*y)
    Q = np.einsum("...ij,...i->...j",u,x/t)
    return .5*(P*P+eig*Q*Q)


def prediction():
    phi = phase_grid(24)
    q,p = initial(phi)
    signs = np.array(list(product((-1.,1.),repeat=2)))
    g = (q@H)[:,None,:]+np.sqrt(NOISE)*signs[None,:,:]
    rows = []
    for k in (.25,1.,4.):
        z = history(phi,k)
        sp = -1/(2*np.sqrt(V0)*(np.sqrt(V0)+1)**2)
        work = .5*np.mean(np.sum(sp*(z-V0)*p**2,axis=1))
        expected = coupling(k,W,E0,np.full((2,2),1/12))
        print("frequency",k,"physical work",work,"prediction",expected,flush=True)
        assert abs(work-expected.sum()) < 1e-11
        if k == 1.:
            assert abs(work+161/17280)<1e-11
        for delta in (.1,.01,.001,.0001):
            h = delta**2
            r = k*delta
            rate = 1/(1/h-1/r+1)
            z1 = (1-r)*z[:,None,:]+r*g*g
            v1 = (1-rate)*V0+rate*z1
            p1 = (1-h)*p[:,None,:]-delta*g
            q1 = (1-h)*q[:,None,:]+delta*p1/(np.sqrt(v1)+1)
            drift = np.mean(modal(q1,p1,v1)-E0,axis=(0,1))/h
            rows.append(dict(kappa=k, delta=delta, low=drift[0],high=drift[1],
                             total=drift.sum(),target_low=expected[0],target_high=expected[1],
                             target=expected.sum(),integral=work))
    return rows


def slow_rhs(state,k):
    # Noiseless slow flow for the independently specified *trajectory* comparison.
    e, v = state[:2], state[2:4]
    s = 1/(np.sqrt(v)+1)
    eig, u = np.linalg.eigh((H*np.sqrt(s)[:,None])*np.sqrt(s))
    B = ((u**2).T/(4*np.sqrt(v)))@(u**2)
    w = np.sqrt(eig)
    dv = (u**2)@(eig*e)/s-v
    dlogw = (u**2).T@(-s*dv/(4*np.sqrt(v)))
    de = -2*e+coupling(k,w,e,B)+e*dlogw
    return np.r_[de,dv,.5*e.sum()]


def averaged(k, n):
    state = np.r_[E0,V0,0.]
    h = .25/n
    for _ in range(n):
        p = slow_rhs(state,k)
        q = slow_rhs(state+.5*h*p,k)
        r = slow_rhs(state+.5*h*q,k)
        t = slow_rhs(state+h*r,k)
        state += h/6*(p+2*q+2*r+t)
    return state


def direct(inv_delta):
    delta = 1/inv_delta
    h = delta**2
    r = np.array([1.,delta**1.5,.25*delta,delta,4*delta])[:,None,None]
    w = 1/(1/h-1/r+1)
    assert np.max(abs((1/r-1)+(1/w-1)-(1/h-1)))<1e-9
    q,p = [np.tile(a,(len(KAPPA),1,1)) for a in initial(phase_grid(12))]
    v = np.broadcast_to(V0, q.shape).copy()
    z = v.copy()
    loss = np.zeros(q.shape[:2])
    for _ in range(inv_delta**2//4):
        g = q@H
        loss += .5*h*(q*g).sum(axis=2)
        p = (1-h)*p-delta*g
        z += r*(g*g-z)
        v += w*(z-v)
        q = (1-h)*q+delta*p/(np.sqrt(v)+1)
    return loss.mean(1),modal(q,p,v).mean(1)


def main():
    save("beat_one", prediction())
    theory = np.array([averaged(k,512) for k in KAPPA])
    assert np.max(abs(theory-np.array([averaged(k,256) for k in KAPPA])))<1e-10
    rows = []
    print("limit",theory[:,4],(1-theory[:,4]/theory[0,4])*100)
    for n in (32,64,128,256,512):
        costs, energies = direct(n)
        print("time grid",n,costs,100*(1-costs/costs[0]),flush=True)
        for i,k in enumerate(NAMES):
            rows.append(dict(method=k, inverse_delta=n, total_cost=costs[i],
                             gain_pct=100*(1-costs[i]/costs[0]), target=theory[i,4],
                             target_gain_pct=100*(1-theory[i,4]/theory[0,4]),
                             low=energies[i,0], high=energies[i,1],
                             low_target=theory[i,0],high_target=theory[i,1]))
    save("beat_path",rows)


if __name__ == "__main__":
    main()
