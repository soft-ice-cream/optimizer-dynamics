"""CPU check of limit.md. Uses all sample sequences, not Monte Carlo."""

import itertools
import numpy as np


def sym(a):
    return (a + a.T) * 0.5


def kron_mean(matrices):
    return sum(np.kron(m, m) for m in matrices) / len(matrices)


def radius(matrices):
    return np.abs(np.linalg.eigvals(kron_mean(matrices))).max()


def noncommuting_data(rng, d):
    factors = rng.normal(size=(4, d, 2))
    samples = factors @ factors.transpose(0, 2, 1)
    lam, u = np.linalg.eigh(samples.mean(axis=0))
    assert lam[0] > 1e-6
    inv_sqrt = (u / np.sqrt(lam)) @ u.T
    return inv_sqrt @ samples @ inv_sqrt


def oracle(p0, noise, steps):
    moments, gains = [p0], []
    for _ in range(steps):
        p = moments[-1]
        a = p @ np.linalg.pinv(p + noise(p), rcond=1e-12, hermitian=True)
        moments.append(sym(p - a @ p))
        gains.append(a)
    return moments, gains


def direct_moments(p0, samples, draws, history):
    """Expand y_k=y_0-sum_s L_ks Gamma_s y_s separately on every path."""
    eye = np.eye(len(p0))
    gradients = []
    moments = []
    for k, row in enumerate(history):
        transform = np.broadcast_to(eye, (len(draws), *eye.shape)).copy()
        for coefficient, prior_grad in zip(row, gradients, strict=True):
            transform -= coefficient @ prior_grad
        moments.append((transform @ p0 @ transform.transpose(0, 2, 1)).mean(axis=0))
        if k < len(history) - 1:
            gradients.append(samples[draws[:, k]] @ transform)
    return moments


def spectral_check(samples, gain, beta):
    d = len(gain)
    eye, zero = np.eye(d), np.zeros((d, d))
    return radius([np.block([[eye + beta - gain @ g, -beta], [eye, zero]]) for g in samples])


def run():
    rng = np.random.default_rng(170704)
    steps = 5
    draws = np.array(list(itertools.product(range(4), repeat=steps)))
    worst_loewner = worst_rate = np.inf
    worst_oracle = worst_perron = worst_white = 0.0
    min_commutator = np.inf
    cases = tests = spectral_tests = 0
    for d in (2, 3, 4):
        for _ in range(3):
            gamma = noncommuting_data(rng, d)
            eye = np.eye(d)
            np.testing.assert_allclose(gamma.mean(axis=0), eye, atol=1e-12)
            comm = np.linalg.norm(gamma[0] @ gamma[1] - gamma[1] @ gamma[0])
            min_commutator = min(min_commutator, comm)
            delta = gamma - eye
            eig, vectors = np.linalg.eigh(kron_mean(delta))
            sigma = eig[-1]
            y = sym(vectors[:, -1].reshape(d, d))
            y /= np.trace(y)
            assert np.linalg.eigvalsh(y)[0] > -1e-12
            np.testing.assert_allclose((delta @ y @ delta).mean(0), sigma * y, atol=1e-12)
            rate = sigma / (1 + sigma)
            white = eye / (1 + sigma)
            worst_white = max(worst_white, abs(radius(eye - white @ gamma) - rate))
            # Compare the exact augmented second-moment spectra of constant gains.
            for _ in range(12):
                v, _ = np.linalg.qr(rng.normal(size=(d, d)))
                gain = (v * rng.uniform(0.04, 0.75, d)) @ v.T
                beta = np.diag(rng.uniform(0, 0.95, d))
                worst_rate = min(worst_rate, spectral_check(gamma, gain, beta) - rate)
                spectral_tests += 1

            # Include an invariant null direction to test a genuinely singular inverse.
            padded = np.pad(gamma, ((0, 0), (0, 1), (0, 1)))
            padded[:, -1, -1] = 1
            u = rng.normal(size=(d, d))
            p = u @ u.T + 0.1 * eye
            p /= np.trace(p)
            for mode, samples, p0 in (
                ("perron", gamma, y),
                ("full", gamma, p),
                ("singular", padded, np.pad(p, ((0, 1), (0, 1)))),
            ):
                cases += 1
                size = len(p0)
                centered = samples - np.eye(size)

                def noise(m):
                    return (centered @ m @ centered).mean(axis=0)

                target, gains = oracle(p0, noise, steps)
                rows = [gains[:k] for k in range(steps + 1)]
                actual = direct_moments(p0, samples, draws, rows)
                worst_oracle = max(worst_oracle, np.max(np.abs(np.array(actual) - target)))
                if mode == "perron":
                    white_rows = [[white] * k for k in range(steps + 1)]
                    white_path = direct_moments(p0, samples, draws, white_rows)
                    for k in range(steps + 1):
                        worst_perron = max(worst_perron, np.max(np.abs(white_path[k] - rate**k * y)))
                for _ in range(8):
                    random_rows = [
                        [0.25 * np.eye(size) + rng.normal(scale=0.08, size=(size, size))
                         for _ in range(k)]
                        for k in range(steps + 1)
                    ]
                    other = direct_moments(p0, samples, draws, random_rows)
                    for k in range(1, steps + 1):
                        worst_loewner = min(worst_loewner, np.linalg.eigvalsh(sym(other[k] - target[k]))[0])
                        tests += 1
    assert min_commutator > 1e-5
    assert min(worst_loewner, worst_rate) >= -1e-10
    assert max(worst_oracle, worst_perron, worst_white) < 1e-10
    print(f"cases={cases} paths_per_case={len(draws)} min_commutator={min_commutator:.6g}")
    print(f"history_tests={tests} min_loewner_margin={worst_loewner:.6g}")
    print(f"oracle_error={worst_oracle:.6g} perron_error={worst_perron:.6g}")
    print(f"spectral_tests={spectral_tests} min_rate_margin={worst_rate:.6g} white_error={worst_white:.6g}")
    print("PASS")


if __name__ == "__main__":
    run()
