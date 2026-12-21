"""Even simulation pairs and boundary-corrected static controls.

The antithetic pair keeps the *same physical parameter* t. All independent
thermal, clock and sensor normals reverse sign, preserving shared clocks.
No test data are used. The clipping control exploits the known uniform prior
for each sensor standard deviation; it is not for fixed unknown designs.
"""
from common import np
from period_core import S
from period_shift import mask
from origin import carriers
from readrisk_core import response, context, feature, actual
from gramaudit_moments import AMP, SIG_LO, SIG_HI, exact_prior


def mirrored(d):
    return d[:7]+tuple(-v for v in d[7:])


def outer(v):
    return v[:, :, None]*v[:, None, :]


def raw(d, m, la, t):
    K = d[7].shape[1]
    y, dy = actual(d, m, AMP*t, la/K)[:2]
    return feature(y, m, dy)


def full_moments(Z, dZ, K, la, t):
    return outer(Z), (AMP*.5*(1.-t*t)*np.sqrt(K)/la)[:, None]*dZ


def projected(d, m, la):
    """Exact finite-K independent sensor scale and matched trend."""
    K = d[7].shape[1]
    if K < 3:
        raise ValueError('need at least three cycles for the residual scale')
    C = (1.-1./K**2)/12.
    j = np.arange(K)
    alpha = (j-.5*(K-1))/K**1.5
    beta = np.r_[np.cumsum(alpha[:0:-1])[::-1], 0.]
    noise = d[9][..., 0]+1j*d[9][..., 1]
    slope = np.einsum('nki,k->ni', noise, alpha)
    increments = np.diff(noise, axis=1)-slope[:, None, :]/(C*K**1.5)
    normalizer = 4.*(K-1)*(1.-1./(2.*C*K**3))
    V = (abs(increments)**2).sum(1)/normalizer
    # All heat and clock terms use the very same microstep random numbers.
    x = (d[0]-1j*d[1])/np.sqrt(2.)
    h = np.sqrt(2.*d[2]*d[3]/S)*np.einsum('nklj,k,lj->nl', d[7], beta, carriers(m))
    v = (1j*x*d[5]/np.sqrt(S))*np.einsum('nklj,k->nl', d[8], beta)
    g = d[6]*slope+np.sqrt(la)*(h+v)/K
    return V, g


class Static:
    """H(s,a) includes the population Gram and RHS at a given chart.

    s contains the true sensor variances. a contains only the denominators
    used to evaluate the measured features. All responses are real scores.
    """
    def __init__(self, d, m, la):
        self.x = (d[0]-1j*d[1])/np.sqrt(2.)
        self.R = response(self.x, m)
        self.a2 = abs(self.R)**2
        self.clock = (self.R.conj()*1j*self.x*d[5]).real
        self.D = d[2]*d[3]
        self.shared = mask(d)
        K = d[7].shape[1]
        self.C = (1.-1./K**2)/12.
        self.H = la*(1.-1./K**4)/120.

    def law(self, s, a):
        F = context(self.x, a)
        I = self.C*self.a2/a
        W = self.clock/a
        J = (self.C*s+self.H*self.D)*self.a2/(a*a)
        # Split the cross term between its two logarithmic derivatives.
        J += self.H*(W**2+(self.shared*W.prod(1))[:, None])
        return F, I, J

    def H0(self, s, a):
        F, I, V = self.law(s, a)
        return outer(F)*V.sum(1)[:, None, None], AMP/3.*F*I.sum(1)[:, None]

    def deriv(self, s, l):
        F, I, V = self.law(s, s)
        dF = np.zeros_like(F)
        dF[:, 3+l] = .8*(1.-F[:, 3+l]**2)
        G = F[:, :, None]*dF[:, None, :]
        dG = G+G.swapaxes(1, 2)
        A = dG*V.sum(1)[:, None, None]-2.*outer(F)*V[:, l,None,None]
        B = AMP/3.*(dF*I.sum(1)[:, None]-F*I[:, l,None])
        return A/s[:, l,None,None], B/s[:, l,None]

    def gaussian(self, s, a, trend, t):
        F, I, V = self.law(s, a)
        g = ((self.R/a).conj()*trend).real.sum(1)
        c = .5*(1.-t*t)-1./3.
        return (outer(F)*(g*g-V.sum(1))[:, None, None],
                AMP*F*(c*I.sum(1))[:, None])


def truncated_rank(sig, v):
    """Map a prior rank to the subset of sensor scales which clip.

    q is the probability of clipping when the standardized variance factor v
    is held fixed. Conditional on v, sig' is uniform on the clipped region.
    """
    w = np.sqrt(np.maximum(1.e-300, v))
    low = np.clip(SIG_LO/w, SIG_LO, SIG_HI)
    high = np.clip(SIG_HI/w, SIG_LO, SIG_HI)
    width = SIG_HI-SIG_LO
    q = np.where(v < 1., (low-SIG_LO)/width, (SIG_HI-high)/width)
    alt = np.where(v < 1., SIG_LO+q*(sig-SIG_LO), SIG_HI-q*(SIG_HI-sig))
    return alt, q


def clipped(y):
    return np.clip(y, SIG_LO**2, SIG_HI**2)


def sensor_corrections(model, sig, scale):
    """Return the linear interior and clipping edge corrections separately."""
    n = len(sig)
    s = sig*sig
    A = np.zeros((n, 5, 5))
    B = np.zeros((n, 5))
    edgeA = A.copy()
    edgeB = B.copy()
    for l in range(2):
        v = scale[:, l]
        da, db = model.deriv(s, l)
        z = s[:, l]*(v-1.)
        A += da*z[:, None, None]
        B += db*z[:, None]
        overflow = clipped(s[:, l]*v)-s[:, l]*v
        alt, q = truncated_rank(sig[:, l], v)
        proj = s.copy()
        proj[:, l] = alt*alt
        ca, cb = model.deriv(proj, l)
        rec = q*(clipped(proj[:, l]*v)-proj[:, l]*v)
        edgeA += da*overflow[:, None, None]-ca*rec[:, None, None]
        edgeB += db*overflow[:, None]-cb*rec[:, None]
    return (A, B), (edgeA, edgeB)


def controls(d, m, la, t):
    K = d[7].shape[1]
    model = Static(d, m, la)
    s = d[6]**2
    V, trend = projected(d, m, la)
    a = clipped(s*V)
    M, B = exact_prior(K, m, la, 48)
    U, b = model.H0(s, s)
    interior, edge = sensor_corrections(model, d[6], V)
    return dict(static=(U-M,b-B), gaussian=model.gaussian(s, a, trend, t),
                interior=interior, edge=edge)


def subtract(moments, ctr, names):
    a, b = moments
    for name in names:
        u, v = ctr[name]
        a = a-u
        b = b-v
    return a, b


def corrected(d, m, la, t, plus=None, minus=None, stages=False):
    """Independent sample blocks, two physical forward/tangent solves each."""
    K = d[7].shape[1]
    ctr = controls(d, m, la, t)
    if plus is None:
        plus = raw(d, m, la, t)
    if minus is None:
        minus = raw(mirrored(d), m, la, t)
    pos, neg = (full_moments(*pair, K, la, t) for pair in (plus, minus))
    both = tuple(.5*(p+n) for p, n in zip(pos, neg))
    names = ('static', 'gaussian', 'interior', 'edge')
    if not stages:
        return subtract(both, ctr, names)
    return dict(path=pos, anti_raw=both, one=subtract(pos,ctr,names),
                anti_base=subtract(both,ctr,names[:2]),
                anti_interior=subtract(both,ctr,names[:3]),
                anti_all=subtract(both,ctr,names))


def solve(A, B, floor=1.e-4):
    """The spectral floor guards the inverse of a signed sample Gram."""
    v, U = np.linalg.eigh(.5*(A+A.T))
    return U@((U.T@B)/np.maximum(v, floor)), np.min(v)
