"""Exact finite-K Gaussian controls in the raw innovations.

Independent dynamic programming and dense solves, plus a 32-kick tangent
of the physical simulator. All states are ordered Re1, Im1, Re2, Im2.
Observations are whitened by their sensor standard deviations. The cost
is the squared norm of hidden shifts and residual observed tangent.
"""
from common import np, save
from period_core import S, draws
from period_bounded import simulate
from ends_transport import AMP
from ends_feedback import green_pair
from dataclasses import dataclass

SEED = 2953000000
D = 4
UNIT = np.eye(D)


@dataclass
class Block:
    # d' = A d + r - B u, observed residual = H d + q - C u.
    A: np.ndarray
    B: np.ndarray
    H: np.ndarray
    C: np.ndarray
    r: np.ndarray
    q: np.ndarray

    def advance(self, d, u):
        return self.A@d+self.r-self.B@u, self.H@d+self.q-self.C@u


@dataclass
class Reduced:
    # Condense one block using the measured output and the endpoint.
    T: np.ndarray
    F: np.ndarray
    A: np.ndarray
    G: np.ndarray
    P: np.ndarray

    def control(self, x, future):
        # F, T are action maps for an affine local term and future gradient.
        q = self.A@x
        p = np.linalg.solve(np.eye(len(x))+future@self.G, future@q)
        return self.T@x+self.F@p

    def compose(self, b):
        # Compose a pair of condensed windows in temporal order.
        I = np.eye(self.A.shape[0])
        W = np.linalg.solve(I+self.G@b.P, I)
        A = b.A@W@self.A
        G = b.G+b.A@W@self.G@b.A.T
        P = self.P+self.A.T@b.P@W@self.A
        return Reduced(None, None, A, sym(G), sym(P))

    def value(self, k):
        # Affine value matrix for k repeated blocks. Doubling, no unstable
        # powers of a symplectic transition matrix are formed.
        I = np.eye(self.A.shape[0])
        v = Reduced(None, None, I, I*0., I*0.)
        a = self
        while k:
            if k%2:
                v = v.compose(a)
            k //= 2
            if k:
                a = a.compose(a)
        return v.P


def sym(M):
    return .5*(M+M.T)


def condense(b):
    H = np.column_stack([b.H, b.q])
    A = np.eye(len(b.r)+1)
    A[:-1] = np.column_stack([b.A, b.r])
    B = np.vstack([b.B, np.zeros(b.B.shape[1])])
    C = b.C
    R = np.linalg.solve(np.eye(len(b.q))+C@C.T, np.eye(len(b.q)))
    T = C.T@R@H
    F = B.T-C.T@R@(C@B.T)
    return Reduced(T, F, A-B@T, sym(B@F), sym(H.T@R@H))


def optimal(blocks, start):
    reduced = [condense(a) for a in blocks]
    a = np.r_[start, 1.]
    P = [None]*len(blocks)+[np.zeros((len(a), len(a)))]
    for k in range(len(blocks)-1, -1, -1):
        b = reduced[k]
        p = P[k+1]
        j = np.linalg.solve(np.eye(len(a))+p@b.G, p@b.A)
        P[k] = sym(b.P+b.A.T@j)
    v = a@P[0]@a
    d = start
    z = []
    for k, b in enumerate(reduced):
        u = b.control(np.r_[d, 1.], P[k+1])
        d = blocks[k].advance(d, u)[0]
        z.append(u)
    return np.stack(z), v


def dense(blocks, start):
    n = len(blocks)
    p, m = blocks[0].C.shape
    L = np.zeros((n*p, n*m))
    f = np.zeros(n*p)
    X = np.zeros((len(start), m*n))
    d = start
    for i, b in enumerate(blocks):
        row = slice(i*p, (i+1)*p)
        col = slice(i*m, (i+1)*m)
        L[row] = b.H@X
        L[row, col] += b.C
        f[row] = b.H@d+b.q
        d = b.A@d+b.r
        X = b.A@X
        X[:, col] += b.B
    return f, L


def objective(blocks, start, U):
    v = np.sum(U**2)
    d = start
    for b, u in zip(blocks, U):
        d, e = b.advance(d, u)
        v += e@e
    return v


def real(a):
    return np.stack([a.real, a.imag], axis=-1).reshape(-1)


def cmplx(a):
    return a[::2]+1j*a[1::2]


def nominal_terms(m, x, heat, speed, eps, shared):
    """The first-order, unperturbed-carrier model at fixed slow state.

    Derive the output map directly, without using feedback.fractions.
    """
    h = eps/S
    t = np.arange(S)
    ang = (2*np.pi/S)*np.outer([1, m], t)
    waves = np.exp(1j*ang)
    p = -1j*waves.conj()
    q = np.sqrt(2.)*(x[:, None]*waves).real
    if np.max(abs(q)) > 4.:
        raise ValueError('nominal state exits the unmodified polynomial region')
    force = np.stack([m*q[0]**(m-1)*q[1], q[0]**m])
    # Per-kick phase-frame response, thermal and clock columns.
    kicks = -h*p*force/np.sqrt(2.)
    c = 3 if shared else 4
    Bt = np.zeros((D, c*S))
    Ct = Bt.copy()
    r = np.zeros(D)
    f = r.copy()
    first = r.copy()
    for l in range(2):
        a = slice(2*l, 2*l+2)
        noise = slice(l*S, (l+1)*S)
        tick = slice(2*S, 3*S) if shared or l == 0 else slice(3*S, 4*S)
        b = np.stack([p[l].real, p[l].imag])
        Bt[a, noise] = np.sqrt(2.*h*heat[l])*b
        clk = 1j*x[l]*np.sqrt(h)*speed[l]
        Bt[a, tick] = np.array([clk.real, clk.imag])[:, None]
        weights = np.stack([waves[l].real, -waves[l].imag])
        weights[:, 1::2] = 0.
        # The demodulator reads q before each kick, so a kick at j is
        # visible only to later even samples in the same period.
        stages = (4./S)*np.einsum('aj,bj->jab', weights, weights)
        suffix = np.cumsum(stages[::-1], axis=0)[::-1]-stages
        for col in (noise, tick):
            Ct[a, col] = np.einsum('jab,bj->aj', suffix, Bt[a, col])
        z = np.stack([kicks[l].real, kicks[l].imag])
        r[a] = z.sum(axis=1)
        f[a] = np.einsum('jab,bj->a', suffix, z)
        first[a] = z[:, 0]
    # The first kick is purely imaginary and contributes zero to sample 0.
    return Bt, Ct, r, f, first


def frozen(m, x, heat, speed, sigma, eps, shared, first=False):
    B, C, r, f, k0 = nominal_terms(m, x, heat, speed, eps, shared)
    g = np.repeat(1./sigma, 2)
    a = .5*k0 if first else np.zeros(D)
    return Block(UNIT, B, np.diag(g), C*g[:, None], r-a, (f-a)*g)


def native(m, x, temp, damp, detune, speed, sigma, eps, shared, first):
    """Exact derivative at zero coupling, thermal noise and clock increments.

    Includes finite damping, detuning, all kick locations and sensor times.
    The total measurement at the reference trajectory is returned separately.
    """
    h = eps/S
    g = np.exp(-2.*damp*h)
    heat = np.sqrt(.5*temp*(1.-g*g))
    phase = np.exp(1j*(np.array([1, m])*2.*np.pi/S+h*detune))
    size = (3 if shared else 4)*S
    # Columns: initial-state tangent, raw thermal & clock source, theta tangent.
    X = np.zeros((2, D+size+1), complex)
    X[0, :2] = [1., 1j]
    X[1, 2:4] = [1., 1j]
    L = X*0.
    Y = np.zeros(2, complex)
    y = x.copy()
    w = np.array([1, m])*2.*np.pi/S
    for j in range(S):
        if j%2 == 0:
            carrier = (4./S)*np.exp(-1j*w*j)/sigma
            Y += y.real*carrier
            L += X.real*carrier[:, None]
        a, b = y.real*np.sqrt(2.)
        if max(abs(a), abs(b)) > 4.:
            raise ValueError('linearization needs the saturated polynomial')
        f = np.array([m*a**(m-1)*b, a**m])
        X = (X.real+1j*g[:, None]*X.imag)*phase[:, None]
        X[:, -1] += 1j*f*g*phase*h*(.5 if j == 0 and first else 1.)/np.sqrt(2.)
        y = phase*(y.real+1j*g*y.imag)
        for l in range(2):
            X[l, D+l*S+j] = -1j*heat[l]*phase[l]
            X[l, D+(2 if shared else 2+l)*S+j] = 1j*y[l]*np.sqrt(h)*speed[l]
    M = lambda Z: np.stack([Z.real, Z.imag], axis=1).reshape(4, -1)
    X, L = M(X), M(L)
    return Block(X[:, :D], X[:, D:-1], L[:, :D], L[:, D:-1], X[:, -1], L[:, -1]), y, real(Y)


def build(m, x, temp, damp, detune, speed, sigma, eps, shared, K, law):
    B, X, Y = [], [], []
    for k in range(K):
        X.append(x)
        if law == 'native':
            a, x, y = native(m, x, temp, damp, detune, speed, sigma, eps, shared, k == 0)
        elif law == 'frozen':
            a = frozen(m, x, temp*damp, speed, sigma, eps, shared, k == 0)
            y = real(x)/np.repeat(sigma, 2)
        else:
            raise KeyError(law)
        B.append(a)
        Y.append(y)
    return B, X, np.concatenate(Y)


def green_control(model, d, n, kind='exact', r=None):
    """Independently diagonalize the 4x4 whitened covariance.

    model is the local frozen block without first-kick correction. Calling
    green_pair here checks the code in the same model used for the exact DP.
    """
    HB = model.H@model.B
    V = HB@HB.T
    v, P = np.linalg.eigh(V)
    a = P.T@(model.H@d)
    b = P.T@(model.H@(model.r if r is None else r))
    left, right = np.array([green_pair(u, n, x, y) for u, x, y in zip(v, a, b)]).T
    diff = P@(left-right)
    if kind == 'exact':
        return HB.T@(P@right)+model.C.T@diff
    if kind == 'end':
        return HB.T@(P@left)
    if kind == 'average':
        weights = 1.-(np.arange(HB.shape[1])%S+.5)/S
        return HB.T@(P@right)+weights*(HB.T@diff)
    raise KeyError(kind)


def finite_control(model, d, n, current=None):
    b = condense(model)
    c = b if current is None else condense(current)
    return c.control(np.r_[d, 1.], b.value(n-1))


def compare_one(blocks, models, first, d0, cap=0.):
    results = {}
    target, opt = optimal(blocks, d0)
    results['exact'] = (opt, 0., 0.)
    for tag in ('sensor', 'end', 'average', 'green', 'period'):
        e0 = 0.
        d = d0
        w = 0.
        triggers = 0
        for k, (b, mod) in enumerate(zip(blocks, models)):
            n = len(blocks)-k
            if tag == 'sensor':
                u = target[k]*0
            elif tag == 'period':
                u = finite_control(mod, d, n, None if k else first)
            else:
                u = green_control(mod, d, n, 'exact' if tag == 'green' else tag)
            if cap > 0. and AMP*np.linalg.norm(u) > cap:
                u = u*cap/(AMP*np.linalg.norm(u))
                triggers += 1
            w += np.sum((u-target[k])**2)
            d, err = b.advance(d, u)
            e0 += u@u+err@err
        results[tag] = (e0, w, triggers)
    return results


def parameters(d, i, m, tau, shared):
    x = (d[0][i]-1j*d[1][i])/np.sqrt(2.)
    K = d[7].shape[1]
    return (m, x, *(v[i] for v in d[2:7]), tau/K, shared, K)


def local_model(pars, x, first=False):
    m, _, temp, gamma, _, speed, sig, eps, shared, _ = pars
    return frozen(m, x, temp*gamma, speed, sig, eps, shared, first)
