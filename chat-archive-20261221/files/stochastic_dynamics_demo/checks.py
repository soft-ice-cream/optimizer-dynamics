"""Numerical checks for the accompanying note. Requires NumPy and SciPy."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import expm
from scipy.special import ndtr


def projection():
    # Two data coordinates, two velocities, non-equilibrium initial velocities.
    # The coupling and initial covariance need not be simultaneously diagonal.
    eye = np.eye(2)
    zero = np.zeros_like(eye)
    omega = np.array([[1., .25], [.25, 1.5]])
    damping = np.diag([2., .5])
    f = np.block([[zero, omega], [-omega, -damping]])
    d = -f-f.T
    k0 = np.block([[zero, zero], [zero, np.diag([.04, .4])]])

    def coeffs(t):
        a = expm(t*f)
        m = a[:, :2]
        k = np.eye(4) + a @ (k0-np.eye(4)) @ a.T
        c = np.linalg.solve(k, m).T
        v = np.linalg.inv(c @ m)
        return k, m, v, v @ c

    discrepancies = []
    for s, t in ((.1, .4), (.4, .8), (.8, 1.3), (1.3, 2.)):
        ks, ms, vs, ls = coeffs(s)
        kt, mt, vt, lt = coeffs(t)
        h = 1e-5
        vd = (coeffs(s+h)[2] - coeffs(s-h)[2])/(2*h)
        for diff in [ls @ ms - eye, lt @ kt @ lt.T - vt,
                     ls @ ks @ expm((t-s)*f.T) @ lt.T - vs, vd - ls @ d @ ls.T]:
            discrepancies.append(float(abs(diff).max()))
    assert max(discrepancies) < 1e-7
    return max(discrepancies)


def train_paths(eta, sampling="iid", n=50000, T=3.):
    # SGD with momentum on four sample Hessians {4,0,0,0}.
    rng = np.random.default_rng(20261217)
    q = np.full(n, np.sqrt(2.))
    p, crossed = np.zeros(n), np.zeros(n, dtype=bool)
    h = np.sqrt(eta)
    for j in range(round(T/eta)):
        if sampling in ("shuffle", "paired"):
            block = 4 if sampling == "shuffle" else 8
            if j % block == 0:
                pick = rng.integers(4, size=n)
            k = j % block
            high = pick == (k if k < 4 else 7-k)
        else:
            high = rng.integers(4, size=n) == 0
        p = (1-eta)*p - 4*h*q*high
        q = q+h*p
        energy = .5*(p*p+q*q-h*q*p)
        crossed |= energy >= 4
    nu = 2*h
    spectrum = 3.
    if sampling in ("shuffle", "paired"):
        blocks = 4*np.eye(4) - 1
        if sampling == "paired":
            blocks = np.hstack((blocks, blocks[:, ::-1]))
        m = blocks.shape[1]
        spectrum = np.mean(abs(blocks @ np.exp(1j*nu*np.arange(m)))**2)/m
    return dict(sampling=sampling, eta=eta, n=n,
                log_sd=float(np.std(np.log(energy))), spectral_sd=float(np.sqrt(T*spectrum/2)),
                median=float(np.median(energy)), mean=float(np.mean(energy)),
                se_mean=float(np.std(energy)/np.sqrt(n)), hit=float(crossed.mean()),
                endpoint=float((energy>=4).mean()))


def averaged(T=3.):
    r, mu, a = 1.5, -.25, np.log(4.)
    sd = np.sqrt(r*T)
    endpoint = ndtr((mu*T-a)/sd)
    return dict(median=np.exp(mu*T), mean=np.exp((mu+r/2)*T), endpoint=endpoint,
                hit=endpoint+np.exp(2*mu*a/r)*ndtr((-mu*T-a)/sd))


def markov():
    # Compare exact 2-state jump linear second moments with the reduced recursion.
    b, d = .9, .2
    threshold = .5*(1-(d*d-(1-b*b))/(b*(d*d+1-b*b)))

    def radius(m):
        return float(np.max(abs(np.linalg.eigvals(m))))

    rows = []
    for p in (0., .5, .8, threshold, .9, 1.):
        r = 1-2*p
        reduced = np.array([[d*d, -2*d*b, b*b], [r*d, -r*b, 0], [1, 0, 0]])
        a = [np.array([[s*d, -b], [1., 0.]]) for s in (1,-1)]
        full = np.block([[(p if i!=j else 1-p)*np.kron(a[j], a[j])
                          for j in range(2)] for i in range(2)])
        assert abs(radius(full)-radius(reduced)) < 1e-10
        assert abs(p-threshold)<1e-10 or (radius(full)<1) == (p<threshold)
        rows.append(dict(flip=p, spectral_radius=radius(full)))
    return rows


def memory():
    n = 100000
    a, rho = .25, .2
    vc = (1-rho)*((1+rho)**2-a*a)/(1+rho)
    rs = np.array([.25, .5, .75])
    gamma = np.sqrt(rs*vc)[:, None]
    rng = np.random.default_rng(20261217)
    x, last, u = np.zeros((3,n)), np.zeros((3,n)), np.zeros(n)
    for _ in range(125):
        previous, u = u, rng.integers(2, size=n)*2.-1
        last, x = x, (a+gamma*u)*x - rho*last + u
    r2 = np.corrcoef(x, previous*u)[:-1, -1]**2
    theory = (1-rs)*rs*vc**2
    assert abs(r2-theory).max() < .01
    return [dict(r=r, prediction=y, measured=z) for r,y,z in zip(rs,theory,r2)]


if __name__ == "__main__":
    out = dict(projection_max_error=projection(), markov=markov(), memory=memory(),
               averaged=averaged(), paths=[train_paths(e) for e in (.01, .0025, .000625)]
               + [train_paths(.000625, rule) for rule in ("shuffle","paired")])
    text = json.dumps(out, indent=2)
    print(text)
    Path(__file__).with_name("checks.json").write_text(text + "\n", encoding="utf-8")
