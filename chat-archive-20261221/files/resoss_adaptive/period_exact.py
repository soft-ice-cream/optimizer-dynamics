"""Independent periodwise Gaussian bridge labels for the 1:m empty model.

Only the draw tuple format is shared with period_core. This module never imports
the simulator, its projector, its labels, or its common utilities. All work is
serial, float64, and local to a period. Inputs are two independently sensed
modes, conditioned on their clocks (including shared clocks).
"""
import os
for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
from math import cos, sin, exp, expm1, sqrt, pi
import numpy as np
from numba import njit

S = 32
STEP_KEYS = ("h", "d", "a", "u", "c", "z", "eh", "eh2_minus_d", "var_h", "ed", "b", "v")


@njit
def _mode(k, mode, freq, h, q, p, temp, gamma, offset, speed, sigma, noise, angle, error,
          means, cov, free, real, weights, orth, gauss, r, qg, pg, aux):
    """Forward impulse response. Orthogonalize four rows in R^(32+2).

    r[j,i] is the displacement at j due to a unit thermal innovation i.
    cov[mode,i,j] is Cov((q_i,xi_i),(q_j,xi_j) | all local constraints)
    for i<=j. The posterior does not use the realised thermal path except
    through its two endpoint and two noisy sensor constraints.
    """
    a = exp(-2*gamma*h)
    b = sqrt(temp*(-expm1(-4*gamma*h)))
    weight = -h*a/b
    omega = 2*pi*freq/S
    x = q
    v = p
    xx = xp = pp = 0.
    qg.fill(0.)
    pg.fill(0.)
    orth.fill(0.)
    yr, yi = sigma*error[0], sigma*error[1]
    for j in range(S):
        f = omega + offset*h + sqrt(h)*speed*angle[j]
        co, si = cos(f), sin(f)
        aux[j, 0], aux[j, 1] = co, si
        aux[j, 2], aux[j, 3] = xx, xp
        free[mode, j], real[mode, j] = x, q
        weights[mode, j] = .5*weight if j == 0 and k == 0 else weight
        for u in range(j):
            r[j, u] = qg[u]
        r[j, j] = 0.
        if j % 2 == 0:
            ar = 2.*sqrt(2.)/S*cos(omega*j)
            ai = -2.*sqrt(2.)/S*sin(omega*j)
            yr += ar*q
            yi += ai*q
            for u in range(j):
                orth[2, u] += ar*qg[u]
                orth[3, u] += ai*qg[u]
        # Unconditional covariance and impulse responses advance separately.
        xp *= a
        pp = pp*a*a+b*b
        xx, xp, pp = (co*co*xx + 2*si*co*xp + si*si*pp,
                      co*si*(pp-xx) + (co*co-si*si)*xp,
                      si*si*xx - 2*co*si*xp + co*co*pp)
        for u in range(j):
            d, e = qg[u], a*pg[u]
            qg[u], pg[u] = co*d+si*e, co*e-si*d
        qg[j], pg[j] = si*b, co*b
        q, p = co*q+si*(a*p+b*noise[j]), co*(a*p+b*noise[j])-si*q
        x, v = co*x+si*a*v, co*a*v-si*x
    for u in range(S):
        orth[0, u], orth[1, u] = qg[u], pg[u]
    orth[2, S], orth[3, S+1] = sigma, sigma

    # Modified Gram-Schmidt on actual independent Gaussian coordinates.
    for j in range(4):
        for t in range(j):
            d = 0.
            for u in range(S+2):
                d += orth[t, u]*orth[j, u]
            for u in range(S+2):
                orth[j, u] -= d*orth[t, u]
        d = 0.
        for u in range(S+2):
            d += orth[j, u]**2
        if not d > 0.:
            raise ArithmeticError("Rank-deficient local constraint matrix")
        g = 0.
        for u in range(S+2):
            orth[j, u] /= sqrt(d)
            g += orth[j, u]*(noise[u] if u < S else error[u-S])
        gauss[j] = g
    for i in range(S):
        mq, me = free[mode, i], 0.
        for t in range(4):
            g = 0.
            for u in range(i):
                g += r[i, u]*orth[t, u]
            aux[i, 4+t] = g
            mq += g*gauss[t]
            me += orth[t, i]*gauss[t]
        means[mode, i, 0], means[mode, i, 1] = mq, me
    for i in range(S):
        # Propagate the prior column for q_i without forming a dense inverse.
        xx, xp = aux[i, 2], aux[i, 3]
        for j in range(i, S):
            x0, x1, x2, x3 = xx, 0., r[j, i], (1. if i == j else 0.)
            for t in range(4):
                d, e = aux[i, 4+t], orth[t, i]
                g, l = aux[j, 4+t], orth[t, j]
                x0 -= d*g
                x1 -= d*l
                x2 -= e*g
                x3 -= e*l
            cov[mode, i, j, 0, 0] = x0
            cov[mode, i, j, 0, 1] = x1
            cov[mode, i, j, 1, 0] = x2
            cov[mode, i, j, 1, 1] = x3
            co, si = aux[j, 0], aux[j, 1]
            xx, xp = co*xx+si*a*xp, co*a*xp-si*xx
    return q, p, complex(yr, yi)


@njit
def _moments(m, mu, cov, w, M):
    """Stein identities for each upper-triangular pair of fine steps.

    Low-mode q moments enter through a bivariate recurrence. High-mode
    factors are linear in q or xi and require only two-point moments.
    """
    p = m-1
    first = second = loss = 0.
    for i in range(S):
        x, z = mu[0, i, 0], mu[0, i, 1]
        vxx, vzx = cov[0, i, i, 0, 0], cov[0, i, i, 1, 0]
        hi, ei = mu[1, i, 0], mu[1, i, 1]
        a, b = m*w[0, i], w[1, i]
        # M[g,h] = E[x_i^g x_j^h]. M[:,0] belongs to the i marginal.
        M[0, 0] = 1.
        M[1, 0] = x
        for g in range(2, m+1):
            M[g, 0] = x*M[g-1, 0]+(g-1)*vxx*M[g-2, 0]
        d = z*M[p, 0]
        if p:
            d += p*vzx*M[p-1, 0]
        first += a*d*hi + b*M[m, 0]*ei
        for j in range(i, S):
            y, u = mu[0, j, 0], mu[0, j, 1]
            vyy, vuy = cov[0, j, j, 0, 0], cov[0, j, j, 1, 0]
            vxy, vux = cov[0, i, j, 0, 0], cov[0, i, j, 0, 1]
            vzy, vzu = cov[0, i, j, 1, 0], cov[0, i, j, 1, 1]
            for l in range(1, m+1):
                M[0, l] = y*M[0, l-1]
                if l > 1:
                    M[0, l] += (l-1)*vyy*M[0, l-2]
                for g in range(1, m+1):
                    M[g, l] = y*M[g, l-1]+g*vxy*M[g-1, l-1]
                    if l > 1:
                        M[g, l] += (l-1)*vyy*M[g, l-2]
            # E[z x^p y^m], E[u x^m y^p], E[z u x^p y^p].
            one = z*M[p, m]+m*vzy*M[p, p]
            two = u*M[m, p]+m*vux*M[p, p]
            both = (z*u+vzu)*M[p, p]
            if p:
                one += p*vzx*M[p-1, m]
                two += p*vuy*M[m, p-1]
                both += p*((z*vux+u*vzx)*M[p-1, p]+(z*vuy+u*vzy)*M[p, p-1])
                both += p*p*(vzx*vuy+vzy*vux)*M[p-1, p-1]
            if p > 1:
                both += p*(p-1)*(vzx*vux*M[p-2, p]+vzy*vuy*M[p, p-2])
            hj, ej = mu[1, j, 0], mu[1, j, 1]
            qq = hi*hj+cov[1, i, j, 0, 0]
            qe = hi*ej+cov[1, i, j, 0, 1]
            eq = ei*hj+cov[1, i, j, 1, 0]
            ee = ei*ej+cov[1, i, j, 1, 1]
            c, d = m*w[0, j], w[1, j]
            value = (a*c*both*qq + a*d*one*qe + b*c*two*eq + b*d*M[m, m]*ee)
            second += value if i == j else 2.*value
            if i == j:
                loss += a*a*M[p, p]*qq + b*b*M[m, m]
    return first, second-loss, second-first*first, loss


@njit
def _loop(q0,p0,th,gam,det,speed,sigma,eta,clk,epsi,m,tau):
    n, K = eta.shape[:2]
    h = tau/(K*S)
    Y = np.empty((n,K,2), np.complex128)
    out = np.empty((n,K,12))
    # Reuse all work arrays, including pair covariances.
    means = np.empty((2,S,2))
    cov = np.empty((2,S,S,2,2))
    ort = np.empty((2,4,S+2))
    gauss = np.empty((2,4))
    free = np.empty((2,S))
    real = np.empty((2,S))
    w = np.empty((2,S))
    response = np.empty((S,S))
    qg, pg = np.empty(S), np.empty(S)
    aux = np.empty((S,8))
    M = np.empty((4,4))
    proj = np.empty((2,4))
    q, p = np.zeros(2), np.zeros(2)
    for i in range(n):
        q[:] = q0[i]
        p[:] = p0[i]
        for k in range(K):
            for l in range(2):
                freq = m if l else 1
                q[l], p[l], Y[i,k,l] = _mode(k, l, freq, h, q[l], p[l], th[i,l], gam[i,l],
                    det[i,l], speed[i,l], sigma[i,l], eta[i,k,l], clk[i,k,l], epsi[i,k,l],
                    means, cov, free, real, w, ort[l], gauss[l], response, qg, pg, aux)
            eh, j2, variance, ed = _moments(m, means, cov, w, M)
            H = D = A = U = C = Z = B = V = 0.
            proj.fill(0.)
            for l in range(2):
                for j in range(S):
                    f = (m*real[0,j]**(m-1)*real[1,j] if l == 0 else real[0,j]**m)*w[l,j]
                    d = (m*free[0,j]**(m-1)*free[1,j] if l == 0 else free[0,j]**m)*w[l,j]
                    H += f*eta[i,k,l,j]
                    D += f*f
                    A += d*eta[i,k,l,j]
                    U += d*d
                    for t in range(4):
                        proj[l,t] += d*ort[l,t,j]
                for t in range(4):
                    var = proj[l,t]**2
                    val = gauss[l,t]*proj[l,t]
                    if t < 2:
                        B += val
                        V += var
                    C += val
                    Z += var
            out[i,k,0],out[i,k,1],out[i,k,2],out[i,k,3] = H,D,A,U
            out[i,k,4],out[i,k,5],out[i,k,6],out[i,k,7] = C,Z,eh,j2
            out[i,k,8],out[i,k,9],out[i,k,10],out[i,k,11] = variance,ed,B,V
    return Y,out


def stats(data, m, tau=.72):
    """Return Y[n,K,2] and per-period moments[n,K,12] in STEP_KEYS order."""
    if m not in (1, 2, 3) or len(data) != 10 or not np.isfinite(tau) or tau <= 0:
        raise ValueError("Invalid frequency, data tuple, or slow duration")
    data = tuple(np.ascontiguousarray(a, dtype=float) for a in data)
    if data[7].ndim != 4:
        raise ValueError("Expected thermal array [n,K,2,32]")
    n, k = data[7].shape[:2]
    shapes = [(n,2)]*7 + [(n,k,2,S)]*2 + [(n,k,2,2)]
    if min(n,k)<1 or any(s != a.shape or not np.isfinite(a).all() for s,a in zip(shapes,data)):
        raise ValueError("Incompatible or nonfinite data")
    if min(data[i].min() for i in (2, 3, 6)) <= 0.:
        raise ValueError("Thermal variance, damping and measurement noise must be positive")
    y, a = _loop(*data, int(m), float(tau))
    if not np.isfinite(a).all() or not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite Gaussian projection")
    if np.min(a[...,8]) < -1.e-8:
        raise ArithmeticError("Negative conditional second central moment")
    return y, a


def from_steps(a):
    """Return score and second density derivative, without mixture factor 1/2."""
    e = a[...,6]
    h = e.sum(axis=1)
    return np.column_stack([h, h*h+(a[...,7]-e*e).sum(axis=1)])


def labels(data, m, tau=.72):
    """Exact first and second labels conditional on c, all endpoints, and Y."""
    return from_steps(stats(data, m, tau)[1])
