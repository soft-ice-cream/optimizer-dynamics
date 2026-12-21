"""Fixed-horizon small-step ratios, conditional on the initial network state.
Only K, m, beta, p and pre-update readout weights enter. No labels or paths.
"""
import numpy as np
from pool_window import save, weights


def energy(w, p, m, beta):
    q = np.repeat(w/m, m)
    n, L = len(q), p*m
    assert n % L == 0
    # A unit gradient at t changes later pre-update positions, never x_t.
    c = np.empty(n)
    tail = 0.
    lag = 0.
    for t in reversed(range(n)):
        c[t] = (tail-lag)/(1-beta)
        tail += q[t]
        lag = beta*(lag+q[t])
    # Independent forward trace for selected perturbations.
    for t in sorted({0, 1, m-1, n//2, n-2, n-1}):
        total, v, x = 0., 0., 0.
        for j in range(n):
            total += q[j]*x
            v = beta*v+float(j==t)
            x += v
        np.testing.assert_allclose(total, c[t], rtol=1e-12, atol=1e-14)
    C = c.reshape(-1, L)
    return L/(L-1)*np.sum((C-C.mean(axis=1, keepdims=True))**2)


def main():
    K = 16
    u, w, _ = weights(K)
    rows = []
    for beta in (.9, 0.):
        for name, m in [("CIFAR",30), ("Digits",67), ("Wisconsin",21), ("Diabetes",16)]:
            for p in [1, 2, K]:
                U, W = [energy(a, p, m, beta) for a in [u, w]]
                if beta == 0 and p == 1:
                    np.testing.assert_allclose(W/U, K*(w@w))
                rows.append(dict(name=name, K=K, m=m, beta=beta, p=p, U=U, W=W, ratio=W/U))
                if beta==.9:
                    print(name, p, "r0", round(W/U, 7))
    save("pool_frozen", rows)


if __name__ == "__main__":
    main()
