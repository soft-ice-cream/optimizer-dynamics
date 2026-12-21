"""Permutation-exact checks for stationary heavy-ball SGD with random reshuffling.

Each epoch is an independent uniform permutation of three individual samples.
The output y is the mean of the three *pre-update* positions. All expectations
use finite enumeration or linear algebra, with no Monte Carlo or burn-in.
Only an affine, constant-step, stationary recursion is validated here.
Run with python -B check_affine.py to regenerate affine.csv beside this file.
"""
import csv
from itertools import permutations, product
from pathlib import Path

import numpy as np


ETA, BETA = 0.35, 0.65
HETERO = np.array([[[1.90, 0.60], [0.60, 0.50]],
                   [[0.50, -0.35], [-0.35, 1.65]],
                   [[1.20, 0.32], [0.32, 1.15]]])
GRADS = np.array([[0.8, -1.1], [-0.7, 0.25], [0.35, 0.9]])
L, P = GRADS.shape
ORDERS = tuple(permutations(range(L)))
I, E = np.eye(2 * P), np.eye(2 * P)[:P]
KS = (1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)


def spectral_radius(a):
    return float(np.max(np.abs(np.linalg.eigvals(a))))


def sym(a):
    return (a + a.T) * 0.5


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def close(a, b, *, atol=1e-12, rtol=1e-11):
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)


def one_epoch(H, order):
    """Build one affine map. The last column applies to a constant 1."""
    state = np.column_stack((I, np.zeros(2 * P)))
    output = np.zeros((P, 2 * P + 1))
    for idx in order:
        output += state[:P] / L
        update = (BETA * state[P:]) - ETA * (H[idx] @ state[:P])
        update[:, -1] -= ETA * GRADS[idx]
        state = np.vstack((state[:P] + update, update))
    return state[:, :-1], state[:, -1], output[:, :-1], output[:, -1]


def solve(H):
    """Solve for stationary mean and covariance on the augmented state."""
    R, b, M, c = map(np.stack, zip(*(one_epoch(H, order) for order in ORDERS)))
    A, B = R.mean(axis=0), M.mean(axis=0)
    lift = np.mean([np.kron(q, q) for q in R], axis=0)
    radius = spectral_radius(lift)
    assert radius < 1 and spectral_radius(A) < 1
    F = np.linalg.solve(I - A, I)
    mean = F @ b.mean(axis=0)
    mean_y = B @ mean + c.mean(axis=0)
    d = R @ mean + b - mean
    e = M @ mean + c - mean_y
    V = d.T @ d / len(R)
    Q = sym(np.linalg.solve(np.eye(lift.shape[0]) - lift, V.ravel()).reshape(I.shape))
    assert np.linalg.eigvalsh(Q).min() >= -1e-12
    close(Q, (R @ Q @ R.transpose(0, 2, 1)).mean(0) + V)
    C0 = (M @ Q @ M.transpose(0, 2, 1)).mean(0) + e.T @ e / len(R)
    # Cross moment Cov(s_{j+1}, y_j). They depend on the same permutation.
    C1 = (R @ Q @ M.transpose(0, 2, 1)).mean(0) + d.T @ e / len(R)
    D = B @ F
    U, u = M + D @ (R - I), e + d @ D.T
    close(U.mean(0), 0)
    close(u.mean(0), 0)
    S = sym((U @ Q @ U.transpose(0, 2, 1)).mean(0) + u.T @ u / len(R))
    # Independent sum of all lag covariances C_l=B A^(l-1) C1 for l>=1.
    close(S, C0 + 2 * sym(D @ C1))
    assert np.linalg.eigvalsh(S).min() >= -1e-12
    return radius, A, B, F, mean, mean_y, Q, C0, C1, D, S


def weights(K, window):
    j = np.arange(K, dtype=float)
    q = np.ones(K) if window == "uniform" else (j + 1) * (K - j)
    return q / q.sum()


def lag_moments(K, window, A, B, C1, D, S):
    """Toeplitz sum rearranged to avoid near-cancellation when S=0.

    For autocorrelation gamma(h) of normalized window weights, use
      V = gamma(0)*S + symmetrized sum of (gamma(h)-gamma(0))*C_h, h>0.
    For h>=K, gamma(h)=0 and the remaining tail is an exact geometric sum.
    """
    def numerator(h):
        n = K - h
        if window == "uniform":
            return n
        # Exact integer dot product of the unnormalized parabolic weights.
        return n * (n + 1) * (n + 2) * (n*n + 2*n + 2 + 5*h*(K + 1)) // 30

    denom = (K if window == "uniform" else K * (K + 1) * (K + 2) // 6) ** 2
    g0 = numerator(0)
    total = (g0 / denom) * S
    lag = C1.copy()
    for h in range(1, K):
        delta = (numerator(h) - g0) / denom
        total += 2 * delta * sym(B @ lag)
        lag = A @ lag
    return sym(total - 2 * (g0 / denom) * sym(D @ lag))


def forward_moments(w, A, B, C0, C1):
    """Independent forward recurrence for weighted partial sum and state."""
    Y = np.zeros_like(C0)
    X = np.zeros_like(C1)
    for t in w:
        Y += t*t*C0 + 2*t*sym(B @ X)
        X = A @ X + t*C1
    return Y


def brute_force(H, w, mean, mean_y, Q):
    """Enumerate every multi-epoch order for K<=4 using raw gradient updates.

    Propagate the state at its stationary mean and at each coordinate shift.
    This recovers the exact effect of Q without enumerating its distribution.
    """
    seqs = np.array(list(product(ORDERS, repeat=len(w))), dtype=int)
    initial = np.vstack((mean, mean + I))
    z = np.broadcast_to(initial, (len(seqs), *initial.shape)).copy()
    x, v = z[:, :, :P], z[:, :, P:]
    y = np.zeros_like(x)
    for j, weight in enumerate(w):
        for t in range(L):
            idx = seqs[:, j, t]
            y += weight * x / L
            v *= BETA
            v -= ETA * (x @ H[idx].transpose(0, 2, 1) + GRADS[idx, None])
            x += v
    close(y[:, 0].mean(0), mean_y)
    Z = y[:, 1:] - y[:, :1]
    offsets = y[:, 0] - mean_y
    return (Z.transpose(0, 2, 1) @ Q @ Z).mean(0) + offsets.T @ offsets / len(y)


def main():
    rows = []
    assert np.linalg.eigvalsh(HETERO).min() > 0
    constant = np.broadcast_to(HETERO.mean(0), HETERO.shape)
    errors, brute_errors = [], []
    for kind, H in [("shared", constant), ("heterogeneous", HETERO)]:
        radius, A, B, F, mean, mean_y, Q, C0, C1, D, S = solve(H)
        print(kind, "lift radius", radius, "S trace", np.trace(S))
        if kind == "shared":
            close(D, np.linalg.solve(H[0], ((1-BETA)*E + BETA*I[P:]) / (L*ETA)))
            close(mean_y, np.linalg.solve(H[0], -GRADS.mean(0)))
            close(S, 0, atol=1e-26)
            # u=0 gives a telescoping boundary term. The parabolic variance
            # constant uses the sum of lag covariances of the state process.
            theory = {"uniform": (2, 2 * D @ Q @ D.T),
                      "parabolic": (3, 12 * D @ (F@Q + Q@F.T - Q) @ D.T)}
        else:
            assert np.linalg.eigvalsh(S).min() > 0
            theory = {"uniform": (1, S), "parabolic": (1, 1.2*S)}
        for window, (power, limit) in theory.items():
            assert np.trace(limit) > 0
            for K in KS:
                w = weights(K, window)
                cov = lag_moments(K, window, A, B, C1, D, S)
                assert np.linalg.eigvalsh(cov).min() >= -1e-16
                forward = forward_moments(w, A, B, C0, C1)
                errors.append(rel(forward, cov))
                close(forward, cov, atol=1e-21, rtol=1e-5)
                independent = ""
                if K <= 4:
                    exact = brute_force(H, w, mean, mean_y, Q)
                    close(exact, cov)
                    independent = rel(exact, cov)
                    brute_errors.append(independent)
                if kind == "shared" and window == "uniform":
                    boundary = D @ (2*Q - 2*sym(np.linalg.matrix_power(A, K) @ Q)) @ D.T
                    close(K*K*cov, boundary)
                scaled = K**power * cov
                err = rel(scaled, limit)
                row = dict(model=kind, window=window, K=K, eta=ETA, beta=BETA,
                           samples_per_epoch=L, permutations=len(ORDERS), lift_radius=radius,
                           trace_cov=np.trace(cov), trace_S=np.trace(S), power=power,
                           scaled_trace=np.trace(scaled), limit_trace=np.trace(limit),
                           asymptotic_relative_error=err, forward_relative_error=errors[-1],
                           brute_relative_error=independent)
                for key, x in (("cov",cov), ("S",S), ("limit",limit)):
                    row.update({key+"_11":x[0,0], key+"_12":x[0,1], key+"_22":x[1,1]})
                rows.append(row)
            print(window, "power", power, "scaled trace", np.trace(scaled),
                  "target", np.trace(limit), "matrix relative error", err)
            assert err < 0.005
    print("max errors, forward", max(errors), "enumeration", max(brute_errors))
    assert max(errors) < 1e-5
    with Path(__file__).with_name("affine.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "cases passed.")


if __name__ == "__main__":
    main()
