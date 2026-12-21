"""Exact scalar RR checks for pool_leak_examples.md. Standard library, CPU only."""
import csv
from fractions import Fraction as Q
from itertools import permutations
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out" / "pool_leak_examples.csv"
K = 16


def mean(xs):
    xs = tuple(xs)
    return sum(xs, Q(0)) / len(xs)


def epoch(lam, h, eta, order):
    """Map a starting x to rho*x+b and the pre-step average M*x+c."""
    rho, b = Q(1), Q(0)
    slopes, shifts = [], []
    for i in order:
        slopes.append(rho)
        shifts.append(b)
        rho, b = (1 - eta*lam[i])*rho, (1 - eta*lam[i])*b - eta*h[i]
    return rho, b, mean(slopes), mean(shifts)


def stationary(lam, h, eta):
    """All permutations are equiprobable. Scalar epoch slopes are identical."""
    m, H = len(lam), mean(lam)
    orders = list(permutations(range(m)))
    assert sum(h) == 0
    T = [sum((lam[p[j]]-H)*h[p[i]] for j in range(m) for i in range(j))
         for p in orders]
    assert T == ([1, 1] if m == 2 else [0, 1, 1, 0, 0, 1])
    maps = [epoch(lam, h, eta, p) for p in orders]
    rho = maps[0][0]
    assert all(r == rho for r, *_ in maps) and abs(rho) < 1
    b0 = mean(b for _, b, _, _ in maps)
    nu = b0 / (1-rho)
    P = mean((b-b0)**2 for _, b, _, _ in maps) / (1-rho**2)
    y0 = mean(M*nu+c for _, _, M, c in maps)
    D = mean(M for _, _, M, _ in maps) / (1-rho)
    us, leaks, yy, xy = [], [], [], []
    for p, (_, b, M, c) in zip(orders, maps):
        # Coefficient pairs act on the centered starting state (x - nu).
        e = M*nu + c - y0
        U, u = M-D*(1-rho), e+D*(b-b0)
        L, l = (1-rho)/(eta*m)-H*M, -(b-b0)/(eta*m)-H*(e+y0)
        us.append((U, u))
        leaks.append((L, l))
        yy.append(P*M*M + e*e)
        xy.append(rho*P*M + (b-b0)*e)
        if m == 2:
            A, delta, sign = sum(lam), lam[1]-lam[0], h[p[0]]
            assert U == sign*eta*delta/4 and u == 0
            assert L == eta*delta*(delta-sign*A)/8
            assert l-L*nu == -eta*delta/4  # Both orders give the same leak at x=0.
    assert mean(U for U, _ in us) == mean(u for _, u in us) == 0
    S = mean(P*U*U + u*u for U, u in us)
    assert S == mean(yy) + 2*D*mean(xy)  # Independent all-lag sum.
    leak_mean = mean(l for _, l in leaks)
    assert leak_mean == -H*y0
    leak_var = mean(P*L*L+(l-leak_mean)**2 for L, l in leaks)
    boundary = 2*D**2*P*(1-rho**K)/K**2
    ratio = (S/K)/boundary
    if m == 2:
        assert P == eta**4*A**2/(4*(1-rho**2))
        assert S == eta**2*delta**2*P/16
        assert ratio == eta**2*delta**2*K/(32*D**2*(1-rho**K))
    power = 5 if m == 2 else 2
    return dict(case=f"hetero_{m}", start="stationary", eta=eta, K=K,
                leak_mean=leak_mean, leak_var=leak_var, S=S, power=power,
                S_scaled=S/eta**power, uniform_boundary=boundary,
                martingale_over_boundary=ratio)


def fixed_variance(w, eta):
    """Two independent checks. Forward covariance and backward response."""
    r, a = (1-eta)**2, 1-eta/2
    P = C = V = Q(0)
    for q in w:
        V += 2*q*a*C + q*q*(a*a*P + eta**2/4)
        C = r*(C+q*a*P) - q*eta**3/2
        P = r*r*P + eta**4
    d = result = Q(0)
    for q in reversed(w):
        result += (eta**2*d-eta*q/2)**2
        d = r*d+a*q
    assert V == result
    return V


def shared(eta, k):
    for p in ((0, 1), (1, 0)):
        r, b, M, c = epoch((1, 1), (1, -1), eta, p)
        assert (1-r)/(2*eta) == M and -b/(2*eta) == c
    U = [Q(1, k)]*k
    W = [Q(6*(j+1)*(k-j), k*(k+1)*(k+2)) for j in range(k)]
    uniform, kay = fixed_variance(U, eta), fixed_variance(W, eta)
    ratio = kay/uniform
    if k <= 2:
        assert U == W and ratio == 1
    if eta == 1:
        assert ratio == k*k*(Q(12, k*(k+1)*(k+2))-W[0]**2)
    return dict(case="shared_2", start="fixed", eta=eta, K=k, leak_mean=0,
                leak_var=0, uniform=uniform, kay=kay, kay_over_uniform=ratio)


def main():
    rows = []
    for n in (10, 100, 1000, 10000, 1000000):
        eta = Q(1, n)
        two = stationary((1, 3), (1, -1), eta)
        three = stationary((1, 2, 3), (1, -1, 0), eta)
        rows.extend((two, three))
        print(f"eta={float(eta):g}   S2/eta^5={float(two['S_scaled']):.10g}"
              f"   S3/eta^2={float(three['S_scaled']):.10g}")
    assert abs(8*two["S_scaled"]-1) < Q(1, 10000)
    assert abs(144*three["S_scaled"]-1) < Q(1, 10000)
    assert abs(2*two["martingale_over_boundary"]/eta**3-1) < Q(1, 10000)
    for eta in (Q(1, 1000), Q(1, 100), Q(1)):
        for k in (1, 2, K):
            row = shared(eta, k)
            rows.append(row)
        assert (row["kay_over_uniform"] > 1) == (eta < 1)
        print(f"eta={float(eta):g}   K={K} fixed Kay/U={float(row['kay_over_uniform']):.10g}")
    # Identical nonlinear gradients g(x)=x+x^2 with x0=1 and eta=0.1.
    x, y = Q(1), Q(4, 5)
    g = lambda t: t+t*t
    assert (g(x)+g(y))/2 - g((x+y)/2) == Q(1, 100)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: float(v) if isinstance(v, Q) else v for k, v in row.items()})
    print(f"{len(rows)} rows verified and exported to {OUT.name}")


if __name__ == "__main__":
    main()
