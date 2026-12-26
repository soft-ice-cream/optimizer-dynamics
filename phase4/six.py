"""Joint Gram diagnostic from six independent redraws. Test with python -Bm phase4.six."""
from itertools import permutations
import math


def _det(rows):
    if len(rows) == 2:
        (a, b), (c, d) = rows
        return a*d-b*c
    (a, b, c), (d, e, f), (g, h, i) = rows
    return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)


def _dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def analyze(b, r, draws):
    """All quantities use original CE units. The absolute mean is descriptive only."""
    if len(draws) != 6 or not math.isfinite(r) or r < 0:
        raise ValueError('need six draws and a nonnegative finite radius')
    for key in ('i', 'ids'):
        if any(key in d for d in draws) and (
                not all(key in d for d in draws) or len({d[key] for d in draws}) != 6):
            raise ValueError(f'missing or repeated draw {key}')
    norm = math.hypot(*b)
    raw = [b] + [draw[key] for key in ('h', 'e', 'q') for draw in draws]
    if not math.isfinite(norm) or norm <= 1e-17 or any(
            len(v) != len(b) or not all(map(math.isfinite, v)) for v in raw):
        raise ValueError('invalid reference or projected vectors')

    # Express all stored binary floats on one integer grid. For integer b,x,y
    # the numerator below divided by B**2 is (x^T K y) / ||b||^2.
    ratios = [[float(t).as_integer_ratio() for t in v] for v in raw]
    grid = max(d for row in ratios for _, d in row)
    ref, *vectors = [[n*(grid//d) for n, d in row] for row in ratios]
    B = _dot(ref, ref)
    along = [_dot(ref, v) for v in vectors]
    cross = [[B*_dot(x, y)-along[i]*along[j] for j, y in enumerate(vectors)]
             for i, x in enumerate(vectors)]

    def estimate(*columns):
        # Use distinct draws for every column on each of the two sides.
        k = len(columns)
        values = []
        for order in permutations(range(6), 2*k):
            left = [6*c + order[j] for j, c in enumerate(columns)]
            right = [6*c + order[k+j] for j, c in enumerate(columns)]
            values.append(_det([[cross[i][j] for j in right] for i in left]))
        denom = len(values) * B**(2*k)
        return r*norm*(sum(values)/denom), r*norm*(sum(map(abs, values))/denom)

    joint, absolute = estimate(0, 1, 2)
    return dict(Gram_heq=joint, Gram_heq_abs=absolute, Gram_he=estimate(0, 1)[0],
                Gram_h=estimate(0, 2)[0], Gram_e=estimate(1, 2)[0])


def tests():
    def check(ok):
        if not ok:
            raise AssertionError('six-draw identity failed')

    b = (2, 0, 0, 0)
    x = dict(h=(2, 2, 0, 0), e=(1, 1, 4, 0), q=(0, 1, 2, 6))
    out = analyze(b, .5, [x]*6)
    check(out == dict(Gram_heq=36., Gram_heq_abs=36., Gram_he=4., Gram_h=10., Gram_e=38.5))
    # Separate pairwise tests can both be positive for a redundant q.
    redundant = analyze(b, .5, [dict(x, q=(0, 3, 4, 0))]*6)
    check(redundant['Gram_heq'] == 0 and min(redundant[k] for k in ('Gram_e', 'Gram_h')) > 0)
    # If both cheap columns coincide the determinant misses an orthogonal q.
    singular = analyze(b, .5, [dict(x, e=x['h'])]*6)
    check(singular['Gram_heq'] == singular['Gram_he'] == 0 and singular['Gram_h'] > 0)

    # Antisymmetry removes linear combinations with common coefficients
    # even before taking expectations, provided all permutations are included.
    draws = [dict(h=(i, 1, i, 0), e=(1, 0, 1, -i), q=(0, i, i*i, 1)) for i in range(6)]
    shift = [dict(d, q=[q-2*e+3*h for q, e, h in zip(d['q'], d['e'], d['h'], strict=True)])
             for d in draws]
    original = analyze(b, .5, draws)
    check(original == analyze(b, .5, draws[::-1]))
    check(original['Gram_heq'] == analyze(b, .5, shift)['Gram_heq'] != 0)

    # All three columns share one random sign per draw. Enumerate the seven
    # possible counts with their exact multiplicities for P(+) = 3/4.
    def noisy(z):
        return dict(h=(0, z, 0, 0), e=(0, 0, z, 0), q=(0, 0, 0, z))
    total = 0
    for k in range(7):
        draws = [noisy(1)]*k+[noisy(-1)]*(6-k)
        v = analyze((1, 0, 0, 0), 1., draws)
        check(v['Gram_heq'] == (-1)**k and v['Gram_heq_abs'] == 1.)
        total += math.comb(6, k)*3**k*v['Gram_heq']
    check(total/4**6 == 1/64)
    return True


if __name__ == '__main__':
    tests()
    print('six-draw checks passed')
