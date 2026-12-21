"""CPU-only checks for confirm_theory.md. No training or random draws."""
import csv
from fractions import Fraction as Q
from itertools import permutations
from math import fsum, isclose
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "out"


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(seq):
    return sum(seq, Q(0)) / len(seq)


def check_rayleigh():
    # Centered time scores are orthogonal to the constant column.
    for n in range(3, 65):
        t = [2*j-n+1 for j in range(n)]
        # tr(PB) equals the sum of the first superdiagonal of P.
        trace = -Q(n-1, n) - Q(sum(x*y for x, y in zip(t, t[1:])), sum(x*x for x in t))
        assert trace/(n-2) == -Q(2, n)
        assert 2*trace != 0


def stationary_s(lam, h, eta):
    """Compute S independently by summing all stationary autocovariances."""
    m = len(h)
    maps = []
    for order in permutations(range(m)):
        a, b = Q(1), Q(0)
        ys, yc = Q(0), Q(0)
        for i in order:
            ys += a
            yc += b
            step = 1-eta*lam[i]
            a, b = step*a, step*b-eta*h[i]
        maps.append((a, b, ys/m, yc/m))
    rho = maps[0][0]
    assert abs(rho)<1 and all(a==rho for a, *_ in maps)
    b0 = mean([b for _, b, _, _ in maps])
    mu = b0/(1-rho)
    var = mean([(b-b0)**2 for _, b, _, _ in maps])/(1-rho**2)
    y0 = mean([s*mu+c for _, _, s, c in maps])
    slope = mean([s for _, _, s, _ in maps])
    vy = mean([var*s*s+(s*mu+c-y0)**2 for _, _, s, c in maps])
    cxy = mean([rho*var*s+(b-b0)*(s*mu+c-y0) for _, b, s, c in maps])
    return vy+2*slope*cxy/(1-rho)


def check_var():
    rows = []
    eta = Q(1, 10**6)
    for m in range(2, 8):
        # Centered curvature and offset values. Include exact degeneracies.
        d = [2*j-m+1 for j in range(m)]
        lam = [m+x for x in d]
        for tag, h in [
            ("pair", [1, -1]+[0]*(m-2)),
            ("proportional", d),
            ("quadratic", [m*x*x-sum(y*y for y in d) for x in d]),
        ]:
            assert sum(d) == sum(h) == 0
            # Direct definition of T, summing all ordered positions in each permutation.
            values = [sum(d[o[j]]*h[o[i]] for j in range(m) for i in range(j))
                      for o in permutations(range(m))]
            hd = sum(a*b for a, b in zip(h, d))
            gram = sum(a*a for a in h)*sum(b*b for b in d)-hd*hd
            exact_var = mean([x*x for x in values])-mean(values)**2
            assert exact_var == Q(gram, 12) and mean(values) == -Q(hd, 2)
            limit = exact_var/m**4  # mean curvature H = m in these checks
            scaled = None
            if m <= 5:
                scaled = stationary_s(lam, h, eta)/eta**2
                assert scaled >= 0 and abs(scaled-limit) <= Q(1, 1000)*max(1, limit)
            rows.append(dict(m=m, case=tag, permutations=len(values), var_T=str(exact_var),
                             gram=gram, S_over_eta2_limit=str(limit),
                             S_over_eta2_at_1e_minus_6=None if scaled is None else float(scaled)))
    save("confirm_theory_var.csv", rows)
    # Match the original example independently with H=2.
    s = stationary_s([1, 2, 3], [1, -1, 0], eta)
    assert abs(144*s/eta**2-1) < Q(1, 10000)
    print(f"{len(rows)} exact permutation checks, S3/eta^2 = {float(s/eta**2):.10g}")


def check_matrix():
    """Noncommuting affine example. Use the full lag sum without constructing u."""
    hs = np.array([[1., 0.], [0., 1.], [-1., 1.], [0., -2.]])
    mats = np.array([[[3., 1.], [1., 2.]], [[2., 0.], [0., 1.]],
                     [[4., -1.], [-1., 3.]], [[1., .5], [.5, 2.]]])
    m = len(hs)
    H = mats.mean(0)
    assert np.linalg.eigvalsh(H).min() > 0 and not hs.sum(0).any()
    assert not np.allclose(mats[0]@mats[1], mats[1]@mats[0])
    dev = mats-H
    orders = list(permutations(range(m)))
    edges = np.stack([dev[j]@hs[i]-dev[i]@hs[j] for j in range(m) for i in range(j)])
    cov = edges.T@edges/12
    values = [sum(dev[p[j]]@hs[p[i]] for j in range(m) for i in range(j)) for p in orders]
    np.testing.assert_allclose(np.cov(values, rowvar=False, bias=True), cov, atol=1e-14)
    inv = np.linalg.inv(H)
    limit = inv@cov@inv.T/m**2

    def full_lag_sum(eta):
        maps = []
        for order in orders:
            # Run the exact updates from zero and both coordinate vectors.
            x = np.array([[0., 1., 0.], [0., 0., 1.]])
            y = np.zeros_like(x)
            for i in order:
                y += x/m
                x -= eta*(mats[i]@x+hs[i,:,None])
            maps.append((x[:, 1:]-x[:, :1], x[:, 0], y[:, 1:]-y[:, :1], y[:, 0]))
        R, b, M, c = [np.stack(column) for column in zip(*maps)]
        nu = np.linalg.solve(np.eye(2)-R.mean(0), b.mean(0))
        r, y = R@nu+b-nu, M@nu+c
        q = y-y.mean(0)
        A = np.mean([np.kron(t,t) for t in R], axis=0)
        assert max(abs(np.linalg.eigvals(A))) < 1
        P = np.linalg.solve(np.eye(4)-A, (r.T@r/len(orders)).ravel()).reshape(2,2)
        G0 = (M@P@M.transpose(0,2,1)).mean(0)+q.T@q/len(orders)
        B = (R@P@M.transpose(0,2,1)).mean(0)+r.T@q/len(orders)
        positive_lags = M.mean(0)@np.linalg.solve(np.eye(2)-R.mean(0), B)
        return G0+positive_lags+positive_lags.T

    rows = []
    for eta in (1.e-3, 1.e-4, 1.e-5, 1.e-6):
        scaled = full_lag_sum(eta)/eta**2
        error = np.linalg.norm(scaled-limit)/np.linalg.norm(limit)
        assert error < 100*eta
        rows.append(dict(eta=eta, relative_error=error,
                         **{f"limit_{i}{j}":limit[i,j] for i,j in [(0,0),(0,1),(1,1)]},
                         **{f"scaled_{i}{j}":scaled[i,j] for i,j in [(0,0),(0,1),(1,1)]}))
    save("confirm_theory_matrix.csv", rows)
    print("Noncommuting matrix check, relative errors", [r["relative_error"] for r in rows])


def weights(k):
    return [Q(1,k)]*k, [Q(6*(j+1)*(k-j), k*(k+1)*(k+2)) for j in range(k)]


def check_windows():
    for k in range(3, 65):
        u, w = weights(k)
        b = [Q((j+1)*(j+2)*(k-j-1)*(k-j-2), 2*k*(k+1)*(k+2)) for j in range(k-2)]
        assert sum(b) == Q((k-1)*(k-2), 60)
        a = [0, 0]+b+[0, 0]
        assert all(w[j]-u[j] == -a[j]+2*a[j+1]-a[j+2] for j in range(k))
        for rho in (Q(1, 2), Q(9, 10), Q(99, 100)):
            assert sum(v*rho**j for j, v in enumerate(w)) < sum(v*rho**j for j, v in enumerate(u))


def exact_variances(w, m, alpha, beta):
    # State (x,v). eta is one, so alpha is the positive curvature eta*a.
    dx, dv, within = Q(0), Q(0), Q(0)
    for weight in reversed(w):
        c = []
        for _ in range(m):
            c.append(-dx-dv)
            dx, dv = (1-alpha)*dx-alpha*dv+weight/m, beta*(dx+dv)
        within += (m*sum(t*t for t in c)-sum(c)**2)/(m-1)
    return within, dx**2


def forward_variances(w, m, alpha, beta):
    # Independent floating-point impulse responses. The first test has x0=1.
    q = [float(a)/m for a in w for _ in range(m)]
    def response(t0):
        x = float(t0 < 0)
        v = result = 0.
        for t in range(max(t0, 0), len(q)):
            result += q[t]*x
            v = beta*v-alpha*x-float(t == t0)
            x += v
        return result
    within = 0.
    for first in range(0, len(q), m):
        c = [response(t) for t in range(first, first+m)]
        avg = fsum(c)/m
        within += m/(m-1)*fsum((x-avg)**2 for x in c)
    return within, response(-1)**2


def check_fixed():
    k, m, beta = 16, 30, Q(9, 10)
    rows = []
    for alpha in (Q(1, 4800), Q(1, 1000), Q(1, 100), Q(2)):
        assert 0 < alpha < 2*(1+beta)
        u, w = weights(k)
        ans = []
        for window in (u, w):
            exact = exact_variances(window, m, alpha, beta)
            forward = forward_variances(window, m, float(alpha), float(beta))
            assert all(isclose(float(a), b, rel_tol=1e-9) for a, b in zip(exact, forward))
            ans.append(exact)
        (ui, ub), (wi, wb) = ans
        assert (wi > ui) == (alpha < Q(1, 100))
        assert (wb > ub) == (alpha == 2)
        rows.append(dict(K=k, m=m, beta=float(beta), eta_a=str(alpha),
                         within_U=float(ui), within_W=float(wi), r_within=float(wi/ui),
                         between_U=float(ub), between_W=float(wb), r_between=float(wb/ub)))
        print(f"eta*a={str(alpha):>7}  within={float(wi/ui):.9f}  between={float(wb/ub):.9f}")
    save("confirm_theory_counter.csv", rows)


def check_mixture():
    # The two reference ratios are obtained directly from the weight sequences.
    u, w = weights(16)
    white = sum(v*v for v in w)/sum(v*v for v in u)
    assert white == Q(58, 51)
    a, b = [exact_variances(weights_, 30, 0, Q(9, 10))[0] for weights_ in (u, w)]
    frozen = b/a
    source = OUT/"pool_val_1001"/"contrasts.csv"
    with source.open(encoding="utf8") as f:
        row, = [r for r in csv.DictReader(f) if float(r["lr"]) == .001 and
                int(r["pool"]) == 1 and r["metric"] == "r"]
    assert Q(row["value"]) < Q(row["high"]) < white < frozen
    print(f"RR1 estimate {float(row['value']):.7f}, upper limit {float(row['high']):.7f},"
          f" white {float(white):.7f}, frozen {float(frozen):.7f}")


if __name__ == "__main__":
    check_rayleigh()
    check_var()
    check_matrix()
    check_windows()
    check_fixed()
    check_mixture()
