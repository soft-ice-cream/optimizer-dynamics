"""Exact checks for the two-level gradient allocation example. No files written."""
from fractions import Fraction as F
from itertools import product


def mean(values):
    xs = list(values)
    return sum(xs, F()) / len(xs)


signs = (-1, 1)
atoms = list(product(signs, signs))
budget = 2600
high_cost = 100


def high(u, w):
    return u + F(w, 8)


def variance(xs):
    mu = mean(xs)
    return mean((x - mu) ** 2 for x in xs)


def optimal(a, d, bias):
    hs = [high(u, w) for u, w in atoms]
    ls = [u + bias for u, w in atoms]
    h, l = variance(hs), variance(ls)
    k = mean(x * y for x, y in zip(hs, ls)) - mean(hs) * mean(ls)
    s = k**2 / (h * l)
    candidates = []
    for m in range(1, budget // d + 1):
        n = (budget - d * m) // a
        alpha = (k / l) * F(n, n + m)
        delta = [x - alpha * y for x, y in zip(hs, ls)]
        assert mean(delta) + alpha * mean(ls) == mean(hs)
        v = variance(delta) / m
        if n:
            v += variance([alpha * y for y in ls]) / n
        assert v == h * ((1 - s) / m + s / (n + m))
        candidates.append((v, m, n, alpha))
    return min(candidates)


if __name__ == "__main__":
    direct = variance([high(*sample) for sample in atoms]) / (budget // high_cost)
    future = optimal(99, 100, 0)
    joint = optimal(4, 104, 1)
    assert direct == F(5, 128)
    assert future == (direct, 26, 0, 0)
    assert joint == (F(13, 3200), 10, 390, F(39, 40))
    samples = list(product(signs, repeat=3))
    mismatch = mean(high(u, w) + joint[3] * (up + 1 - u) for u, w, up in samples)
    same_batch = mean(high(u, w) + up * ((up + 1) - (u + 1)) for u, w, up in samples)
    assert mismatch == F(39, 40)
    assert same_batch == 1
    print("direct variance", direct, float(direct))
    print("future-only (variance, m, n, alpha)", future)
    print("cheap history (variance, m, n, alpha)", joint)
    print("mismatched marginal bias", mismatch, "same-batch bias", same_batch)
