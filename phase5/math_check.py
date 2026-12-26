"""Exact finite laws for THEORY.md. No training, data, model or third-party imports."""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import combinations, product
from math import cosh, exp, isclose, log, prod
from struct import pack, unpack


# Independent centred laws with respective variances 2, 2 and 3.
B = ((-1, F(2, 3)), (2, F(1, 3)))
S = ((-2, F(1, 3)), (1, F(2, 3)))
D = ((-1, F(3, 4)), (3, F(1, 4)))


def events(*laws):
    for row in product(*laws):
        yield tuple(F(x) for x, _ in row), prod(p for _, p in row)


def check(condition, label):
    if not condition:
        raise AssertionError(label)


def mean(v):
    return sum(v, F(0))/len(v)


def dot(x, y):
    return mean([a*b for a, b in zip(x, y, strict=True)])


def sub(x, y):
    return tuple(a-b for a, b in zip(x, y, strict=True))


def scalar(b, s, d):
    # Pure S, D and SD effects must disappear in paired differences.
    return 500 + 2*b + 7*s - 11*d + 5*s*d + 3*b*s - 4*b*d + 5*b*s*d


def initial(b, d):
    return 500 - b + 3*d + 2*b*d


def scores(grid):
    a, b, c, d = grid
    A, M = (a*b+c*d)/4, (a*d+b*c)/4
    C, P = (a*c+b*d)/4, dot(grid, grid)/2
    I, N, T = A-M, C-M, P-A-C+M
    check(T == (a-b-c+d)**2/8, "three-way contrast")
    check(P-A == ((a-b)**2+(c-d)**2)/8, "readout contrast")
    check(P-C == ((a-c)**2+(b-d)**2)/8, "suffix contrast")
    check(mean(grid)**2/2 == M + I/2 + N/2 + T/4, "grid mean")
    return A, M, I, N, T, P


def risk(grid, forecast):
    a, b, c, d = (v-forecast for v in grid)
    return (a*d+b*c)/4


def scalar_checks():
    total = [F(0)]*10
    for (b, bp), p in events(B, B):
        m = 2*(b-bp)
        f0, f1 = -(b-bp), 3*(b-bp)
        cond = [F(0)]*5
        for (s, t, u, v), q in events(S, S, D, D):
            grid = tuple(scalar(b, i, j)-scalar(bp, i, j)
                         for i, j in product((s, t), (u, v)))
            a, c, e, g = grid
            now = tuple(initial(b, j)-initial(bp, j) for j in (u, v))
            x, y = now
            A0, M0, I0, N0, T0, _ = scores(now+now)
            check(A0 == M0 == x*y/2 and I0 == T0 == 0, "empty suffix")
            values = scores(grid)
            check(scores(tuple(-z for z in grid)) == values, "swap")
            cross = (x*(c+g)+y*(a+e))/8
            obs = (*values, M0, N0, cross, (mean(grid)-m)**2/2)
            total = [z+p*q*w for z, w in zip(total, obs, strict=True)]
            r0, r1 = risk(grid, f0), risk(grid, f1)
            check(r0-r1 == (f1-f0)*(mean(grid)-(f0+f1)/2), "risk difference")
            check(values[1]-r1 == f1*mean(grid)-f1*f1/2, "gain over zero")
            sign = (f1 > 0)-(f1 < 0)
            obs = (mean(grid), values[1], r0, r1, sign*mean(grid)/2)
            cond = [z+q*w for z, w in zip(cond, obs, strict=True)]
        check(cond == [m, m*m/2, (m-f0)**2/2, (m-f1)**2/2, abs(m)/2],
              "conditional on the two first batches")
    # Computed separately from orthogonal monomials in scalar() and initial().
    check(total == [44, 8, 36, 96, 300, 440, 2, 24, -4, 141], total)
    return total


def finite_readout():
    # A probe of n distinct images, each with an independent random augmentation.
    means, scales = (-4, 1, 7, 2), (2, 0, 3, 1)
    size, n = len(means), 2
    values = [mean([means[i]+k*scales[i] for i, k in zip(ids, signs, strict=True)])
              for ids in combinations(range(size), n)
              for signs in product((-1, 1), repeat=n)]
    var = mean([(x-mean(values))**2 for x in values])
    between = mean([(x-mean(means))**2 for x in means])
    within = mean([s*s for s in scales])
    check(var == (F(size-n, size-1)*between+within)/n, "finite readout variance")


def logits(b, s, d):
    a, c = b*(1+s*d)+s, b*(2*d+s)-s
    raw = tuple(x+17*b-10*s for x in (a, c, -a-c))
    return tuple(x-mean(raw) for x in raw)


def function_checks():
    total = [F(0)]*4
    for (b, bp, s, t, u, v), p in events(B, B, S, S, D, D):
        z = (b-bp, bp-b, F(0))
        x, y = [[sub(logits(b, i, j), logits(bp, i, j)) for j in (u, v)]
                for i in (s, t)]
        A = sum(dot(r, r) for r in x+y)/8
        M = sum(dot(x[j], y[j]) for j in range(2))/4
        C = sum(dot(z, r) for r in x+y)/8
        other = (dot(x[0], y[1])+dot(x[1], y[0]))/4
        residual = [sub(x[j], y[j]) for j in range(2)]
        check(A-M == sum(dot(r, r) for r in residual)/8, "function interaction")
        check(-A <= M <= A, "function sample bound")
        k = F(-2, 3)
        pred = tuple(k*w for w in z)
        risk_hat = sum(dot(sub(x[j], pred), sub(y[j], pred)) for j in range(2))/4
        check(risk_hat == M-2*k*C+k*k*dot(z, z)/2, "lagged function risk")
        total = [a+p*w for a, w in zip(total, (A, M, C, other), strict=True)]
    # E_S z = b*(1, 2*d, -1-2*d). E_{S,D} z = b*(1, 0, -1).
    check(total == [28, F(52, 3), F(2, 3), F(4, 3)], total)
    return total


def ce_examples():
    def ce(z):
        return log(sum(exp(x) for x in z))-z[0]

    # Two equiprobable first batches. The first has zero logits for both suffixes.
    a, b = (1., -1.), (-1., 1.)
    check(mean([dot(a, a), dot(b, b)]) == -dot(a, b), "opposite logits")
    M_ce = (mean([ce(a), ce(b)])-ce((0., 0.)))**2/4
    check(isclose(M_ce, log(cosh(1))**2/4) and M_ce > 0, "M_f=0 < M_CE")
    x, y = (0., 1., -1.), (0., -1., 1.)
    check(isclose(ce(x), ce(y)) and dot(sub(x, y), sub(x, y)) > 0, "M_CE=0 < M_f")
    for u, v in product(product((-2, 0, 3), repeat=3), repeat=2):
        w = sub(u, v)
        w = tuple(z-mean(w) for z in w)
        check((ce(u)-ce(v))**2 <= 2*len(w)*dot(w, w)+1.e-13, "CE Lipschitz")


def policy_checks():
    law = ((0, F(49, 100)), (1, F(49, 100)), (10, F(2, 100)))
    forecast = {0: F(55, 100), 1: F(45, 100), 10: F(10)}
    M = R = best = value = mag = F(0)
    for (u, v), p in events(law, law):
        m, d = u-v, forecast[u]-forecast[v]
        signed = ((d > 0)-(d < 0))*m
        check(0 <= (abs(m)-signed)/2 <= abs(m-d), "pointwise regret")
        M += p*m*m/2
        R += p*(m-d)**2/2
        best += p*abs(m)/2
        value += p*signed/2
        mag += p*abs(d)/2
    # Integrate the quantile step function against 2t-1.
    t = quantile = F(0)
    for u, p in law:
        quantile += u*p*(2*t+p-1)
        t += p
    check(quantile == best and 3*value**2 <= 3*best**2 <= M, "Gini bound")
    check(3*(best-value)**2 <= 4*R and 3*(mag-value)**2 <= R, "separable score")
    check((M, R, value) == (F("2.0139"), F(".29645"), F("-.0539")), "risk vs choice")
    return M, R, best, value


def skew_check():
    # Condition on a non-tied B,B'. Its squared difference is a positive factor.
    skew = ((1, F(99, 100)), (-99, F(1, 100)))
    cross = [(s*t/2, p) for (s, t), p in events(skew, skew)]
    check(sum(x*p for x, p in cross) == 0, "zero memory")
    check(sum(p for x, p in cross if x > 0) == F(".9802"), "skewed signs")


def free_motion(arm, decay):
    """Compare the closed form with direct bias-corrected, zero-gradient steps."""
    one = Decimal(1)
    b1, b2, eps = map(Decimal, (".9", ".999", "1e-8"))
    rho_inf = 2/(1-b2)-1
    tol = Decimal("1e-48")
    rate, decay_step, rect, scale, effective = {}, {}, {}, {}, {}
    for t in range(34, 49):
        rate[t] = Decimal(".001")*(Decimal(t)/225 if arm == "W" else one)
        decay_step[t] = 1-rate[t]*decay
        c = 1-b2**t
        rho = rho_inf-2*t*b2**t/c
        check(rho > 5, "rectified regime")
        rect[t] = (one if arm == "W" else
                   ((rho-4)*(rho-2)*rho_inf/((rho_inf-4)*(rho_inf-2)*rho)).sqrt())
        scale[t] = rate[t]*rect[t]*c.sqrt()/(1-b1**t)
        effective[t] = eps*(c.sqrt() if arm == "W" else one)

    def update(t, x, m, v):
        # m and v are raw moments AFTER the current step's gradient.
        m_hat = m/(1-b1**t)
        if arm == "W":
            delta = rate[t]*m_hat/((v/(1-b2**t)).sqrt()+eps)
        else:
            adaptive = (1-b2**t).sqrt()/(v.sqrt()+eps)
            delta = rate[t]*m_hat*rect[t]*adaptive
        return decay_step[t]*x-delta

    def product_decay(start, end):
        return prod((decay_step[j] for j in range(start, end+1)), start=one)

    def factors(t, s):
        lo = k = hi = Decimal(0)
        for j in range(35, t+1):
            h = j-34
            root = (b2**h).sqrt()
            r = product_decay(j+1, t)*scale[j]/scale[34]*b1**h
            lo += r*effective[34]/effective[j]
            k += r*(s+effective[34])/(root*s+effective[j])
            hi += r/root
        return lo, k, hi

    theta33, theta_a = Decimal(".375"), Decimal("-.125")
    for raw in ("0", "1e-22", "1e-8", ".001", "10"):
        s = Decimal(raw)
        for sign in (-1, 1):
            m, v = sign*Decimal(".74")*s, s*s
            theta_b = update(34, theta33, m, v)
            w = theta_b-decay_step[34]*theta33
            x = theta_a
            for t in range(35, 49):
                m, v = b1*m, b2*v
                x = update(t, x, m, v)
                lo, k, hi = factors(t, s)
                base = product_decay(35, t)*theta_a
                check(lo-tol <= k <= hi+tol, "coefficient interval")
                check(abs(x-base-k*w) < tol, "closed-form free trajectory")
                check(abs(x-base-hi*w) <= (hi-lo)*abs(w)+tol, "replay error")
    # Independently accumulate the displacement-only comparison by recurrence.
    replay = Decimal(0)
    for t in range(35, 49):
        replay = (decay_step[t]*replay
                  + scale[t]/scale[34]*(b1/b2.sqrt())**(t-34))
    check(abs(hi-replay) < tol, "replay multiplier")
    return lo, hi


def motion_checks():
    # An FP32 addition can erase the displacement even if subtraction uses FP64.
    def single(x):
        return unpack("f", pack("f", x))[0]

    x, w = 1., 2.**-26
    check(single(x+w)-x == 0 and single(x+8*w) > x, "rounding loss")
    with localcontext() as context:
        context.prec = 60
        for arm, weight in product("WR", ("0", ".05")):
            lo, hi = free_motion(arm, Decimal(weight))
            limit = Decimal(".0878" if arm == "W" else ".00312")
            check(0 < hi-lo < limit*lo, "relative free displacement bound")
            print(f"Free motion {arm} wd={weight}: k-={lo:.8f} k+={hi:.8f}")


def tests():
    a = scalar_checks()
    finite_readout()
    f = function_checks()
    ce_examples()
    v = policy_checks()
    skew_check()
    motion_checks()
    print("Scalar model: A M BS BD BSD P M0 BD0 C0t noise =", *a)
    print("Function: A M C0t cross-image M =", *f)
    print("Choice: M R V* V =", *map(float, v))
    print("All checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="run all checks (default)")
    parser.parse_args()
    tests()
