"""Positive finite-endpoint teacher with a matching period covariance.

A development control for independent audit. The original nonlinear simulator
is replayed at both signed endpoints. Only the choice of predictable shift uses
the local fixed-state oscillator approximation. The block tridiagonal solve
uses direct elimination for short windows and cyclic reduction for long ones.
"""
from common import np
from scipy.special import expit
from period_core import S, njit, quadrature
from period_bounded import derivatives
from period_shift import mask
from ends_transport import prep, initial, AMP
from ends_feedback import fractions
from origin import carriers
from math import sqrt, pi, sin, cos, exp


@njit
def spd(A, B):
    """Solve A X = B with a small positive matrix, in place."""
    for i in range(4):
        for j in range(i+1):
            v = A[i, j]
            for k in range(j):
                v -= A[i, k]*A[j, k]
            if j == i:
                if not v > .0:
                    raise ArithmeticError('nonpositive factor in condensed period')
                A[i, j] = 1./sqrt(v)
            else:
                A[i, j] = v*A[j, j]
    for i in range(4):
        for j in range(B.shape[1]):
            v = B[i, j]
            for k in range(i):
                v -= A[i, k]*B[k, j]
            B[i, j] = v*A[i, i]
    for i in range(3, -1, -1):
        for j in range(B.shape[1]):
            v = B[i, j]
            for k in range(i+1, 4):
                v -= A[k, i]*B[k, j]
            B[i, j] = v*A[i, i]


@njit
def eliminate(D, E, D0, f0, r, n):
    # Solve P_i = a_i P_{i-1} + b_i for i = n-1,...,1.
    a = np.zeros((4, 5))
    b = np.empty((4, 5))
    m = np.empty((4, 4))
    for k in range(n-1, 0, -1):
        for i in range(4):
            for j in range(4):
                w = D[i, j]
                for l in range(4):
                    w += E[i, l]*a[l, j]
                m[i, j] = w
                b[i, j] = -E[j, i]
            v = r[i]
            for l in range(4):
                v -= E[i, l]*a[l, 4]
            b[i, 4] = v
        spd(m, b)
        a, b = b, a
    y = np.empty((4, 1))
    for i in range(4):
        for j in range(4):
            w = D0[i, j]
            for l in range(4):
                w += E[i, l]*a[l, j]
            m[i, j] = w
        v = f0[i]
        for l in range(4):
            v -= E[i, l]*a[l, 4]
        y[i, 0] = v
    spd(m, y)
    w0 = y[:, 0].copy()
    w1 = a[:, 4].copy()
    for i in range(4):
        for l in range(4):
            w1[i] += a[i, l]*w0[l]
    return w0, w1


@njit
def invert(D):
    m = D.copy()
    B = np.eye(4)
    spd(m, B)
    return B


@njit
def cyclic(D, E, D0, f0, r, n):
    # Eliminate odd indices of the n-1 interior block. The endpoint of a
    # reduced window may have a different diagonal and source. Taking the
    # final Schur complement recovers P_1 explicitly, without inverting E.
    if n < 4:
        return eliminate(D, E, D0, f0, r, n)
    h = n-1
    Q = D.copy()
    L = D.copy()
    R = D.copy()
    B = E.copy()
    p = r.copy()
    v = r.copy()
    u = r.copy()
    while h >= 3:
        inv = invert(Q)
        down = B@inv
        up = B.T@inv
        L -= down@B.T
        v -= down@p
        left = up@B
        right = down@B.T
        left_x = up@p
        right_x = down@p
        if h%2 == 1:
            R -= left
            u -= left_x
        else:
            end = B@invert(R)
            R = Q-left-end@B.T
            u = p-left_x-end@u
        Q = Q-left-right
        p = p-left_x-right_x
        B = -down@B
        h = (h+1)//2
    if h == 2:
        w = B@invert(R)
        L -= w@B.T
        v -= w@u
    inv = invert(L)
    h0 = E@inv
    w0 = invert(D0-h0@E.T)@(f0-h0@v)
    w1 = inv@(v-E.T@w0)
    return w0, w1


@njit
def moment_add(D, E, D0, B, C, i0, i1):
    # Add one independent column. C is its effect on the current period
    # and B on the endpoint. The process covariance is B B^T.
    for i in range(i0, i1):
        for j in range(i0, i1):
            a = C[i]*C[j]
            D0[i, j] += a
            D[i, j] += a+(B[i]-C[i])*(B[j]-C[j])
            E[i, j] += C[i]*(B[j]-C[j])


@njit
def stages(x, d, n, m, eps, heat, speed, sig, both, P, frac, alt, first,
           keep_force=True, keep_observation=True, use_cyclic=True):
    # Whiten the state by the sensor standard deviation in each component.
    D = np.eye(4)*2.
    D0 = np.eye(4)
    E = -np.eye(4)
    r = np.zeros(4)
    f = np.zeros(4)
    h = eps/S
    B = np.empty(4)
    C = np.empty(4)
    T = np.empty(4)
    W = np.empty(4)
    thermal = np.empty(2)
    clk = np.empty(2, np.complex128)
    for l in range(2):
        thermal[l] = sqrt(2.*h*heat[l])/sig[l]
        clk[l] = 1j*x[l]*speed[l]*sqrt(h)/sig[l]
        f[2*l] = d[l].real/sig[l]
        f[2*l+1] = d[l].imag/sig[l]
    for j in range(S):
        q = sqrt(2.)*(1j*P[0, j]*x[0].conjugate()).real
        p = sqrt(2.)*(1j*P[1, j]*x[1].conjugate()).real
        g = derivatives(q, p, m)
        for l in range(2):
            t = P[l, j]*thermal[l]
            z = clk[l]
            a = -P[l, j]*(g[0] if l == 0 else g[1])*(h/(sqrt(2.)*sig[l]))
            b = frac[j]*t+alt[l, j]*t.conjugate()
            w = frac[j]*z+alt[l, j]*z.conjugate()
            k = frac[j]*a+alt[l, j]*a.conjugate()
            if first and j == 0:
                k *= .5
            if not keep_force:
                k = .5*a
            s = 2*l
            B[s], B[s+1] = t.real, t.imag
            C[s], C[s+1] = b.real, b.imag
            T[s], T[s+1] = z.real, z.imag
            W[s], W[s+1] = w.real, w.imag
            r[s] += a.real
            r[s+1] += a.imag
            f[s] += k.real
            f[s+1] += k.imag
            moment_add(D, E, D0, B, C, s, s+2)
            if not both:
                moment_add(D, E, D0, T, W, s, s+2)
        if both:
            moment_add(D, E, D0, T, W, 0, 4)
    if not keep_observation:
        # Diagnostic: replace the exact current-period displacement
        # covariance by the integrated Brownian covariance, leaving f fixed.
        for i in range(4):
            for j in range(4):
                v = D[i, j]+E[i, j]+E[j, i]
                a = 1. if i == j else 0.
                D0[i, j] = a+v/3.
        for i in range(4):
            for j in range(4):
                a = 1. if i == j else 0.
                D[i, j] = 2.*D0[i, j]
                E[i, j] = .5*D0[i, j]-1.5*a
    if use_cyclic and n > 28:
        u, v = cyclic(D, E, D0, f, r, n)
    else:
        u, v = eliminate(D, E, D0, f, r, n)
    left = np.empty(2, np.complex128)
    right = np.empty(2, np.complex128)
    for l in range(2):
        left[l] = complex(u[2*l], u[2*l+1])/sig[l]
        right[l] = complex(v[2*l], v[2*l+1])/sig[l]
    return left, right


@njit
def shift(x, d, n, m, eps, heat, speed, sig, both, P, frac, alt, first,
          keep_force=True, keep_observation=True, use_cyclic=True):
    u, v = stages(x, d, n, m, eps, heat, speed, sig, both, P, frac, alt, first,
                  keep_force, keep_observation, use_cyclic)
    B = np.empty((2, S))
    C = np.empty((2, S))
    h = eps/S
    radius = 0.
    for j in range(S):
        for l in range(2):
            delta = u[l]-v[l]
            G = v[l]+frac[j]*delta+alt[l, j]*delta.conjugate()
            B[l, j] = sqrt(2.*h*heat[l])*(P[l, j].conjugate()*G).real
            C[l, j] = sqrt(h)*speed[l]*(x[l].conjugate()*G).imag
            radius += B[l, j]**2
        if both:
            C[0, j] += C[1, j]
            C[1, j] = C[0, j]
        radius += C[0, j]**2
        if not both:
            radius += C[1, j]**2
    return B, C, radius


@njit
def history(xp, xn, s, temp, gamma, detune, speed, sensor, heat, clock,
            shared, m, tau, amp, Q, P, frac, alt, cap, force, observation, details, U, V):
    n, K = heat.shape[:2]
    eps = tau/K
    h = eps/S
    root = sqrt(h)
    f = np.zeros((n, 2, K, 2), np.complex128)
    info = np.zeros((n, 6))
    q = np.empty((2, 2))
    p = np.empty((2, 2))
    X = np.empty(2, np.complex128)
    d = np.empty_like(X)
    g = np.empty(2)
    beta = np.empty(2)
    diff = np.empty(2)
    for i in range(n):
        for l in range(2):
            g[l] = exp(-2.*h*gamma[i, l])
            beta[l] = sqrt(temp[i, l]*(1.-g[l]**2))
            diff[l] = temp[i, l]*gamma[i, l]
            q[0, l], q[1, l] = sqrt(2.)*xp[i, l].real, sqrt(2.)*xn[i, l].real
            p[0, l], p[1, l] = -sqrt(2.)*xp[i, l].imag, -sqrt(2.)*xn[i, l].imag
        z = 0.
        for k in range(K):
            for l in range(2):
                a = complex(q[0, l], -p[0, l])/sqrt(2.)
                b = complex(q[1, l], -p[1, l])/sqrt(2.)
                X[l] = (a+b)*.5
                d[l] = (a-b)*(.5/amp)
                info[i, 2] += abs(d[l]/sensor[i, l])**2
                info[i, 3] = max(info[i, 3], abs(d[l]))
            B, C, norm = shift(X, d, K-k, m, eps, diff, speed[i], sensor[i],
                               shared[i], P, frac, alt, k == 0, force, observation, True)
            radius = amp*sqrt(norm)
            info[i, 4] = max(info[i, 4], radius)
            a = 1.
            if cap > 0. and radius > cap:
                info[i, 5] += 1.
                a = cap/radius
            info[i, 1] += norm*a*a
            for j in range(S):
                for l in range(2):
                    z += a*B[l, j]*heat[i, k, l, j]
                    if l == 0 or not shared[i]:
                        z += a*C[l, j]*clock[i, k, l, j]
                    if details:
                        U[i, k, l, j] = a*B[l, j]
                        V[i, k, l, j] = a*C[l, j]
                for bnd in range(2):
                    t = amp if bnd == 0 else -amp
                    off = (amp*s[i]-t)*a
                    force0 = derivatives(q[bnd, 0], q[bnd, 1], m)
                    for l in range(2):
                        f[i, bnd, k, l] += complex(Q[l, 0, j], Q[l, 1, j])*q[bnd, l]
                        impulse = heat[i, k, l, j]+off*B[l, j]
                        tick = clock[i, k, l, j]+off*C[l, j]
                        pm = g[l]*(p[bnd, l]-t*h*(.5 if k == j == 0 else 1.)*force0[l])+beta[l]*impulse
                        phase = 2.*pi*(1 if l == 0 else m)/S+h*detune[i, l]+root*speed[i, l]*tick
                        c, a0 = cos(phase), sin(phase)
                        x = q[bnd, l]
                        q[bnd, l], p[bnd, l] = c*x+a0*pm, c*pm-a0*x
        info[i, 0] = amp*(z+amp*s[i]*info[i, 1])
    return f, info


def bundle(d, m, tau, rng, amp=AMP, mode='free', width=1., details=False, cap=1.,
           force=True, observation=True):
    """Drop-in audit for the positive paired teacher. Always uses true sensor taps.

    force=False assumes half of the endpoint forcing for the first reading.
    observation=False substitutes the integrated Brownian covariance.
    Disabling both recovers the original feedback with kind='exact'.
    """
    if amp <= 0. or tau <= 0. or m not in (1, 2, 3):
        raise ValueError('bad experiment')
    a = prep(d, m, tau, mode, width)
    xp, jp = initial(a, amp)
    xn, jn = initial(a, -amp)
    M = .5*(np.exp(jp)+np.exp(jn))
    s = np.where(rng.random(len(jp)) < np.exp(jp)/(2.*M), 1., -1.)
    U, V = [np.empty_like(d[7]) if details else np.zeros((1, 1, 1, 1)) for _ in range(2)]
    raw, info = history(xp, xn, s, *d[2:9], mask(d), m, tau, amp, quadrature(m),
                      carriers(m), *fractions(m, 'exact'), cap, force, observation, details, U, V)
    noise = d[9][..., 0]+1j*d[9][..., 1]
    obs = d[6][:, None, :]*noise
    delta = (raw[:, 0]-raw[:, 1])/d[6][:, None, :]
    h = .5*(jp-jn)+info[:, 0]
    r = .5*(delta.conj()*noise).real.sum((1, 2))
    e = .25*(abs(delta)**2).sum((1, 2))
    result = dict(p=raw[:, 0]+obs, a=raw[:, 1]+obs, hprior=.5*(jp-jn), s=s, M=M,
                  w=expit(2*h), wneg=expit(-2*h), Tp=np.tanh(h+r+e), Ta=np.tanh(h+r-e),
                  info=info, shift=e)
    if details:
        result.update(xp=xp, xn=xn, jp=jp, jn=jn, heat=U, clk=V, field=a)
    if not all(np.isfinite(v).all() for k, v in result.items() if k != 'field'):
        raise ArithmeticError('nonfinite audit label')
    return result
