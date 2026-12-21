"""Check the harmonic reproduction claims only. No learning or endpoint labels.

The old weights are the two deployed low tiers of hybrid. The separate construction
below illustrates the existence proof. It is not wired into any experiment.
"""
from mixed_data import draw_designs, deploy_weight, categories, Spec
from curve_fourier import harmonics
import numpy as np
from scipy.optimize import linprog


def anchor_nodes(x, n):
    if n not in (11, 21, 41, 81, 161):
        raise ValueError(n)
    target = np.arange(-5, 6) * (np.pi / 11.)
    anchors = np.argmin(abs(x[80:241, None] - target), axis=0) + 80
    assert len(set(anchors)) == 11
    # Add the most distant available central grid index. The proof only needs
    # distinct indices and the inclusion of the original eleven anchors.
    j = list(anchors)
    candidates = np.arange(80, 241)
    distance = np.min(abs(candidates[:, None] - anchors), axis=1)
    for _ in range(n - 11):
        k = candidates[distance.argmax()]
        j.append(k)
        distance = np.minimum(distance, abs(candidates - k))
    return np.sort(j), anchors


def stable(x, m, n):
    j, anchors = anchor_nodes(x, n)
    phi = harmonics(x, m)
    phi[:, 0] /= np.sqrt(2.)
    A = phi[j]
    Q = np.zeros((len(x), n))
    Q[:, np.searchsorted(j, anchors)] = phi @ np.linalg.pinv(phi[anchors])
    assert np.max(abs(Q).sum(1)) < 4.
    p = x[j]
    z = np.clip(x, p[0], p[-1])
    left = np.clip(np.searchsorted(p, z) - 1, 0, n - 2)
    t = (z - p[left]) / (p[left + 1] - p[left])
    L = np.zeros_like(Q)
    L[np.arange(len(x)), left] = 1. - t
    L[np.arange(len(x)), left + 1] = t
    V = L + (phi - L @ A) @ np.linalg.pinv(A)
    d = abs(V - L).sum(1)
    b = abs(Q - L).sum(1)
    mix = np.ones(len(x))
    pick = d > 5.
    mix[pick] = (5. - b[pick]) / (d[pick] - b[pick])
    W = Q + mix[:, None] * (V - Q)
    W[j] = np.eye(n)
    assert abs(W - L).sum(1).max() <= 5. + 1.e-10
    return j, W


def rational_witness(x, j):
    """Certify one obstruction on the stored angular grid with rational bounds."""
    from fractions import Fraction as F
    from math import factorial
    assert list(j) == [108, 127, 135, 136, 154, 160, 176, 180, 188, 201, 209]
    c = [F(n, 10**8) for n in
         (188649621, -356518834, 309523287, -241654074, 40264041, -45994088, -1972348)]
    radius = sum(map(abs, c[1:])) * F(10**61, factorial(61))

    def approx(i):
        a = F.from_float(float(x[i]))
        out = c[0]
        for k in (1, 2, 3):
            t = 2 * k * a
            assert abs(t) < 10
            co = sum((-1)**(e//2) * t**e / factorial(e) for e in range(0, 61, 2))
            si = sum((-1)**(e//2) * t**e / factorial(e) for e in range(1, 61, 2))
            out += c[k] * co + c[3+k] * si
        return out
    assert max(abs(approx(i)) for i in j) + radius < F(1000001, 1000000)
    assert approx(87) - radius > F(1096, 100)
    print('rational witness bounds PASS')


def main():
    delta = 9. / 320. * 1.045
    bound = np.sqrt(3.5) / (1. / np.sqrt(2.) - np.sqrt(56.) * delta)
    print('anchor norm bound', bound)
    assert bound < 4.
    bad = []
    stats = []
    checks = []
    for r in range(20):
        for key, design in draw_designs(r).items():
            x, _ = categories(design)
            H = harmonics(x, design.m)
            for n, kind in [(11, 'risk'), (21, 'uniform')]:
                j, _, W = deploy_weight(design, n, kind)
                A = H[j]
                assert np.linalg.matrix_rank(A) == H.shape[1]
                assert abs(W.sum(1) - 1.).max() < 1.e-10
                assert abs(W).sum(1).max() < 6. + 1.e-10
                stats.append((n, abs(W @ A - H).max()))
                # If H A^+ has row norms <= 6 then a feasible reproducer exists
                # for that cap. Otherwise try a dual witness at its worst row.
                norms = abs(H @ np.linalg.pinv(A)).sum(1)
                i = int(norms.argmax())
                if norms[i] > 6.:
                    res = linprog(-H[i], A_ub=np.vstack([A, -A]),
                                  b_ub=np.ones(2*n), bounds=(None, None), method='highs')
                    assert res.success
                    c = res.x / max(abs(A @ res.x))
                    assert H[i] @ c > 6. + 1.e-4
                    bad.append((key, r, n, i, float(H[i] @ c)))
                if key == 'C4' and r == 2 and n == 11:
                    rational_witness(x, j)
                    c = np.array([1.88649621, -3.56518834, 3.09523287, -2.41654074,
                                  .40264041, -.45994088, -.01972348])
                    print('witness', j, 'max on nodes', abs(A @ c).max(),
                          'value at 87', H[87] @ c)
                    assert abs(A @ c).max() < 1.000001 and H[87] @ c > 10.96
            for n in (11, 21, 41, 81, 161):
                j, W = stable(x, design.m, n)
                checks.append((abs(W @ H[j] - H).max(), abs(W).sum(1).max()))
    print('deployed harmonic defects, min and max')
    for n in (11, 21):
        v = [err for count, err in stats if count == n]
        print(n, len(v), min(v), max(v))
    print('row norm 6 obstructions', bad)
    assert len(bad) == 9 and all(v[2] == 11 for v in bad)
    print('new design checks, max defect, max row norm', len(checks), np.max(checks, axis=0))
    assert len(checks) == 400 and max(e for e, s in checks) < 1.e-11
    assert max(s for e, s in checks) <= 6. + 1.e-10
    # Orthogonal 21-point design of the analytic counterexample.
    d = Spec(m=3, tau=.81, nu=2*np.pi/(21*.45*.9))
    x, _ = categories(d)
    A = harmonics(x[80:241:8], 3)
    assert np.max(abs(A.T @ A - np.diag([21.] + [10.5]*6))) < 1.e-12
    print('PASS')


if __name__ == '__main__':
    main()
