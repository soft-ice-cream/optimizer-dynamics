"""CPU checks of detuning.md, independent of the large-model implementation."""
from fractions import Fraction as F

import numpy as np


def threshold(lam, beta, noise):
    """Compute 1 / lambda_max(T) on real symmetric matrices in a Frobenius basis."""
    c = (1 - beta) / (1 + beta)
    ell = lam[:, None] + lam
    total = c[:, None] + c
    prod = np.outer(c, c)
    omega = c * lam
    w = (prod * ell**2 - (omega[:, None] - omega)**2 / prod) / (2 * total)
    norm = ell ** (-0.5)
    basis = []
    for i, j in zip(*np.triu_indices(len(lam))):
        x = np.zeros_like(ell)
        x[i, j] = x[j, i] = 1 if i == j else 1 / np.sqrt(2)
        basis.append(x)
    t = []
    for x in basis:
        y = norm * x
        z = norm * ((noise @ y @ noise).mean(axis=0) + w * y)
        t.append([np.sum(z * e) for e in basis])
    assert np.allclose(t, np.transpose(t), atol=1e-12, rtol=1e-12)
    return 1 / np.linalg.eigvalsh(t)[-1], w


def spectral_radius(hs, beta, alpha):
    """Direct lifted recurrence for [x_t, x_{t-1}] with independent draws."""
    eye = np.eye(len(beta))
    b = np.diag(beta)
    eta = alpha * (eye - b)
    lifted = []
    for h in hs:
        a = np.block([[eye + b - eta @ h, -b], [eye, 0 * eye]])
        lifted.append(np.kron(a, a))
    return np.max(np.abs(np.linalg.eigvals(np.mean(lifted, axis=0))))


def response_error(lam, beta, alpha, w):
    """Compare entrywise inverses to direct 2 by 2 cross-Sylvester solves."""
    eta = alpha * (1 - beta)
    a = 1 + beta - eta * lam
    modes = [np.array([[p, -b], [1.0, 0.0]]) for p, b in zip(a, beta)]
    gram = np.zeros_like(w)
    for i, j in np.ndindex(gram.shape):
        mat = np.eye(4) - np.kron(modes[i], modes[j])
        gram[i, j] = np.linalg.solve(mat, [eta[i] * eta[j], 0, 0, 0])[0]
    return np.max(np.abs(gram * ((lam[:, None] + lam) / alpha - w) - 1))


def random_checks():
    rng = np.random.default_rng(912607)
    peak = residual = 0.0
    count = 0
    for n in (2, 3, 4):
        for _ in range(8):
            z = rng.normal(size=(9, n, n))
            hs = z.transpose(0, 2, 1) @ z / n
            lam, u = np.linalg.eigh(hs.mean(axis=0))
            hs = u.T @ hs @ u
            eps = hs - np.diag(lam)
            cap = 0.97
            base, _ = threshold(lam, np.full(n, cap), eps)
            energy = (eps**2).mean(axis=0) / (2 * np.sqrt(np.outer(lam, lam)))
            energy += np.diag((1 - cap) / (1 + cap) * lam / 2)
            ceiling = 1 / np.linalg.eigvalsh(energy)[-1]
            previous = 0.0
            for beta in (np.zeros(n), np.full(n, 0.9), np.full(n, cap),
                         rng.uniform(0, cap, n)):
                critical, w = threshold(lam, beta, eps)
                if np.ptp(beta) == 0:
                    assert previous < critical <= base + 1e-11
                    previous = critical
                assert critical <= ceiling + 1e-11
                rates = [spectral_radius(hs, beta, f * critical) for f in (.95, 1., 1.05)]
                assert rates[0] < 1 < rates[2]
                peak = max(peak, abs(rates[1] - 1))
                residual = max(residual, response_error(lam, beta, .83 * critical, w))
                count += 1
    assert max(peak, residual) < 1e-10
    print(f"{count} cases, max |rho-1|={peak:.3g}, max Gram residual={residual:.3g}")


def rank_one_gain(beta, alpha, q):
    """Rational check on the two fast modes after scaling x_t by q^(-t/2)."""
    lam = (F(1), F("1.01"))
    eta = [alpha * (1 - b) for b in beta]
    p = [1 + b - e * x for b, e, x in zip(beta, eta, lam)]
    for bi, pi in zip(beta, p):
        assert 0 <= bi < q and q * pi**2 < (q + bi)**2
    gain = F(0)
    for i, j in np.ndindex(2, 2):
        u = beta[i] * beta[j] / q**2
        den = (1 - u)**2 - (1 + u) * p[i] * p[j] / q
        den += (beta[j] * p[i]**2 + beta[i] * p[j]**2) / q**2
        gain += F(".49")**2 * eta[i] * eta[j] * (1 - u) / (q * den)
    return gain


def example():
    near = rank_one_gain([F(".99")] * 2, F("2.088"), F(1))
    q = F(".9885")
    split = rank_one_gain([F(".82"), F(".945")], F(3), q)
    z = F(".002088")
    assert near > 1 > split
    assert ((1 - z) / (1 + z))**2 > F(".99") > q
    assert (1 + q - 3 * (1 - q) * F(".001"))**2 < 4 * q
    print(f"rational checks passed, gains={float(near):.10f}, {float(split):.10f}")
    h = np.diag([1, 1.01, .001])
    d = .49 * np.outer([1, 1, 0], [1, 1, 0])
    hs = np.stack([h + d, h - d])
    assert np.linalg.eigvalsh(hs).min() > 0
    rates = [spectral_radius(hs[:, :2, :2], np.array([.82, .945]), 3),
             spectral_radius(hs, np.array([.82, .945, float(q)]), 3)]
    assert rates[0] < float(q) and abs(rates[1] - float(q)) < 1e-9
    print(f"fast rho={rates[0]:.10f}, full rho={rates[1]:.10f}")
    plain = spectral_radius(hs[:, :2, :2], np.zeros(2), .51)
    assert plain < .49 < rates[0]
    print(f"fast pair alone, SGD rho={plain:.10f}")


if __name__ == "__main__":
    random_checks()
    example()
