"""Independent CPU checks of a two-sample weak-coupling witness and a BatchNorm counterexample.

No fitted weights, simulation banks, or random data are used. All expectations over
initial angles/actions are integrated exactly by short product cubatures. The clock
expectation is checked both by analytic trigonometric moments and Hermite quadrature.
"""
from common import levels, np, record


MEAN = (.45 + 1.85) / 2
MOM2 = MEAN**2 + 1.4**2 / 12
MOM4Q = 1.5 * MOM2
EK2 = (.28**2 + .28 * .96 + .96**2) / 3
W = 2 * np.pi / 32


def ctrig(v, phi, shared):
    """E[sin(alpha1)], E[sin(alpha2)], and E[sin(alpha_i)cos(alpha_j)]."""
    m = np.exp(-v / 2) * np.sin(W)
    n = np.exp(-2 * v) * np.sin(phi)
    p = np.exp(-(5 + 4 * shared) * v / 2) * np.sin(W + phi)
    q = np.exp(-(5 - 4 * shared) * v / 2) * np.sin(W - phi)
    return m, n, (p + q) / 2, (p - q) / 2, np.exp(-2 * v) * np.sin(2 * W) / 2


def phys(eps, K2, ga, gb, u, v, ab, ba, aa):
    d = eps / 32
    a, b = np.exp(-2 * d * ga), np.exp(-2 * d * gb)
    return .5 * K2 * d**2 * (
        4 * a**2 * u * ab * MEAN**2
        + 2 * a * b * u * ba * MOM4Q
        + 4 * a * b * v * aa * MEAN**2)


def avg(eps, K2, ga, gb, clock, shared, co1, co2):
    d = eps / 16
    a, b = np.exp(-d * ga), np.exp(-d * gb)
    w = np.exp(-2 * clock**2 * d * (1 - int(shared)))
    return .5 * K2 * d**2 * w * (
        a * co1 * (b * MEAN**2 / 2 - a * MOM2 / 4)
        - a * b * co2 * MEAN**2 / 2)


def coefficients(eps, order):
    t, w = np.polynomial.legendre.leggauss(order)
    u, v, c, d = np.meshgrid(t, t, t, t, indexing="ij")
    weights = np.prod(np.meshgrid(w / 2, w / 2, w / 2, w / 2, indexing="ij"), axis=0)
    ga, gb = .1375 + .0825 * u, .1375 + .0825 * v
    clock, delta = 1.125 + .625 * c, 1.3 * d
    s = clock**2 * eps / 32
    phi = 2 * W + delta * eps / 32
    ans = np.zeros(2)
    for shared in (0, 1):
        p = phys(eps, EK2, ga, gb, *ctrig(s, phi, shared))
        a = avg(eps, EK2, ga, gb, clock, shared,
                np.exp(-s) * np.cos(2 * W), np.exp(-4 * s) * np.cos(2 * phi))
        ans += .5 * np.array([(z * weights).sum() for z in (p, a)])
    return ans


def check_clock():
    x, w = np.polynomial.hermite.hermgauss(16)
    x = x * np.sqrt(2)
    weights = np.outer(w, w) / np.pi
    errors = []
    for shared in (0, 1):
        for v in (.001, .005, .035):
            phi = 2 * W - .0012
            u = W + np.sqrt(v) * x[:, None]
            z = phi + 2 * np.sqrt(v) * (x[:, None] if shared else x[None, :])
            su, sz = np.sin(u), np.sin(z)
            terms = [su, sz, su * np.cos(z), sz * np.cos(u), su * np.cos(u)]
            a = np.array([(y * weights).sum() for y in terms])
            errors.append(abs(a - ctrig(v, phi, shared)).max())
    return max(errors)


def verify_solver(eps, ga, gb, clock, delta, shared, k, z):
    """Fix the clock increments. Compare two physical substeps and one averaged step.

    The second-order coefficient of E[Y0*Y1] contains only terms linear in the
    earlier thermal innovation. Its mean is zero, so it can be set to zero here.
    """
    action = MEAN + 1.4 * np.array([-1., 1.]) / np.sqrt(12)
    angle = (np.arange(9) + .125) * 2 * np.pi / 9
    j, l, u, v = (a.ravel() for a in np.meshgrid(action, action, angle, angle, indexing="ij"))
    X = np.column_stack([np.sqrt(j) * np.exp(1j * u), np.sqrt(l) * np.exp(1j * v)])
    Q = np.sqrt(2) * X.real
    V = -np.sqrt(2) * X.imag
    d = eps / 32
    A = np.exp(-2 * d * np.array([ga, gb]))
    C = np.array([W, 2 * W + d * delta])
    increments = np.array(z, dtype=float)
    if shared:
        increments[:, 1] = increments[:, 0]
    angles = C + clock * np.sqrt(d) * np.array([1, 2]) * increments
    phase = clock * np.sqrt(d) * np.array([1, 2]) * increments.sum(0)
    s1, s2 = np.sin(angles)
    c1 = np.cos(angles[0])
    p = phys(eps, k**2, ga, gb, s2[0], s2[1], s1[0] * c1[1], s1[1] * c1[0], s1[0] * c1[0])
    a = avg(eps, k**2, ga, gb, clock, shared, *np.cos(2 * C + phase))
    par = dict(q=Q, p=V, delta=np.full(len(X), delta), clock=np.full(len(X), clock),
               shared=np.full(len(X), bool(shared)), gamma=np.tile([ga, gb], (len(X), 1)))

    def trajectory(lam):
        q = Q.copy()
        v = V.copy()
        for f in angles:
            levels.gen.v_kick(v, q, .5 * lam * d * k)
            q, v = levels.gen.rotate(q, v * A, f)
            levels.gen.v_kick(v, q, .5 * lam * d * k)
        par["kappa"] = np.full(len(X), lam * k)
        path = levels.low_path(par, np.zeros((1, len(X), 2)), np.exp(1j * phase)[None, :], 2 * d, "avg")
        avgpos = np.sqrt(2) * (path[:, -1, :] * np.exp(2j * W * np.array([1, 2]))).real
        return np.stack([q.sum(1), avgpos.sum(1)])

    out = []
    for lam in (1., 8.):
        curve = (.5 * (trajectory(lam) + trajectory(-lam)) - trajectory(0.)) / lam**2
        observed = (curve * Q.sum(1)).mean(1)
        out.append(abs(observed - np.array([p, a])).max())
    return max(out)


def bn_gap(eps=1.e-5):
    # Two rows with opposite labels, one feature, train-mode population variance.
    x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    a = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + eps)
    b = np.logaddexp(0., a * np.array([-1., 1.])).mean(1)
    observed = b.mean() - b[[0, 3]].mean()
    predicted = .5 * np.log(np.cosh(.5 / np.sqrt(1 + eps)))
    assert abs(observed - predicted) < 1.e-14
    return observed


def cone_check():
    """Recover both coefficients from an independent polar quadrature of exp(k a.v - k² v.H.v / 2)."""
    def project(n, k, W0, C):
        beta = 2 * np.pi * np.arange(n) / n
        r = np.exp(-2j * beta)
        # Ignore only a constant trace term in the exponent. Pairing signs is implicit in the grid.
        h = k * np.real(W0 * np.exp(1j * beta)) + .25 * k**2 * np.real(C * r.conj())
        p = np.exp(h - h.max())
        p /= p.sum()
        return np.sum(p * r), p, r

    def tau(x):
        return np.divide(np.tanh(x), x, out=np.ones_like(x), where=np.abs(x) > 1.e-15)

    ratios, errors, violations = [], [], []
    for k in (.3, 1., 2.):
        for w in (.1, 1., 4., 10.):
            for d in (.12, 2., 10.):
                for phi in (.03, .17, .6, 1.3, 2.9):
                    C = d * np.exp(1j * phi)
                    m, p, r = project(4096, k, w, C)
                    b = m.imag / C.imag
                    a = (m.real - b * C.real) / w**2
                    bound = .25 * k**2
                    ratio = a / b
                    reflection = bound * (p * r.imag**2 * tau(bound * r.imag * C.imag)).sum()
                    errors.append(abs(b - reflection))
                    violations.extend([-b, b - bound, tau(k * w) - ratio, ratio - 1])
                    ratios.append(ratio)
    # Strong signal halfway between arbitrary orientations gives a counterexample for a fixed grid.
    w = 20 * np.exp(1j * np.pi / 31)
    grid = abs((project(24, 1., w, 0.)[0] * np.exp(-2j * np.angle(w))).imag)
    dense = abs((project(4096, 1., w, 0.)[0] * np.exp(-2j * np.angle(w))).imag)
    assert max(errors) < 2.e-12 and max(violations) < 2.e-10 and grid > 1.e-7 and dense < 1.e-14
    return dict(cases=len(ratios), min_ratio=min(ratios), max_ratio=max(ratios),
                max_violation=max(0., max(violations)), reflection_error=max(errors),
                outside_ray_24=grid, outside_ray_4096=dense)


def fourth_order():
    """Check both fixed and mixed strength expansions, retaining the trace correction."""
    beta = 2*np.pi*np.arange(512)/512
    u = np.exp(1j*beta)
    W = 1.3+.6j
    B = .5-.9j
    trace = 2.8
    A = W**2
    P = A-B
    results = {}
    for mode, base in (("fixed", np.array([1.])), ("mixture", np.array([.28, .62, .96]))):
        diff = []
        for strength in (.25, .125, .0625, .03125):
            k = base[:, None]*strength
            log = k*np.real(W*u)-.25*k**2*(trace+np.real(B*u**2))
            y = np.exp(log).mean(0)
            exact = (y*u.conj()**2).sum()/y.sum()
            m2, m4 = np.mean(k**2), np.mean(k**4)
            approx = m2*P/8 - m4*abs(W)**2*A/48 + (m4-m2**2)*(abs(W)**2-trace)*P/32
            diff.append(abs(approx-exact))
        rate = np.log2(diff[-2]/diff[-1])
        assert abs(rate-6.) < .05
        results[mode] = dict(errors=diff, last_order=rate)
    return results


def run():
    checks = dict(bn_gap=bn_gap(), clock_error=check_clock(), cone=cone_check(), fourth_order=fourth_order())
    errors = []
    for eps in (.06, .015):
        small = coefficients(eps, 8)
        rich = coefficients(eps, 16)
        assert rich[0] > 0 > rich[1]
        checks[str(eps)] = dict(physical=rich[0], averaged=rich[1], quadrature_gap=abs(small - rich).max())
        for shared in (0, 1):
            for params in ((.055, .22, 1.75, 1.3, .96), (.22, .055, .5, -1.3, .28), (.12, .14, .86, .3, .66)):
                ga, gb, c, det, k = params
                errors.append(verify_solver(eps, ga, gb, c, det, shared, k, [[.7, -.91], [-.33, .81]]))
    checks["solver_error"] = max(errors)
    assert max(checks["solver_error"], checks["clock_error"]) < 2.e-14
    assert max(checks[str(e)]["quadrature_gap"] for e in (.06, .015)) < 1.e-17
    record("independent_theory", checks)
    print(checks)


if __name__ == "__main__":
    run()
