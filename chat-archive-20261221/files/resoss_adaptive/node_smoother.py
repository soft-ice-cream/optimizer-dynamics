"""Conditional supervision for one uncoupled oscillator. Requires only NumPy."""
import numpy as np

# Bound temporary arrays independently of the training set size.
_BLOCK = 1024


def _block(y, angle, q, p, a, b, sigma, h):
    """Process one chunk. All time-major arrays below are private scratch space."""
    n, steps = angle.shape
    y = np.ascontiguousarray(y.reshape(n, steps // 2).T, dtype=np.float64)
    c = np.array(angle.T, dtype=np.float64, order="C", copy=True)
    if not (np.isfinite(c).all() and np.isfinite(y).all()):
        raise ValueError("Observations and angles must be finite")
    s = np.sin(c)
    np.cos(c, out=c)
    R = (4. * sigma)**2
    if np.any((R == 0.) & (y[0] != q)):
        raise ValueError("The exact observation at time zero must equal q0")
    a2, b2 = a * a, b * b
    qq = qp = pp = np.zeros(n, dtype=np.float64)
    # The backward sweep only needs the predicted position and the first
    # column of its joint covariance with momentum. P0 is exactly zero.
    m, Q, C = np.empty_like(c), np.empty_like(c), np.empty_like(c)
    for t in range(steps):
        m[t], Q[t], C[t] = q, qq, qp
        if t == steps - 1:
            break
        # y[0] carries no information about the thermal innovations.
        if t > 0 and t % 2 == 0:
            v = qq + R
            if np.any(v <= 0.):
                raise ValueError("Degenerate innovation after time zero")
            err = (y[t // 2] - q) / v
            q, p = q + qq * err, p + qp * err
            rr = R / v
            qq, qp, pp = qq * rr, qp * rr, pp - qp * (qp / v)
        # Damp and perturb momentum, then rotate both the mean and covariance.
        ct, st = c[t], s[t]
        p = a * p
        q, p = ct * q + st * p, ct * p - st * q
        qp, pp = a * qp, a2 * pp + b2
        cs = ct * st
        cc, ss = ct * ct, st * st
        cross = (2. * cs) * qp
        qq, qp, pp = (cc * qq + ss * pp + cross,
                      cs * (pp - qq) + (cc - ss) * qp,
                      ss * qq + cc * pp - cross)

    # Backpropagate the conditional log likelihood through the innovations.
    # E[xi_t | Y] = b (s_t rq_next + c_t rp_next), so b cancels in u.
    u = np.empty_like(c)
    rq = rp = np.zeros(n, dtype=np.float64)
    for t in range(steps - 1, -1, -1):
        ct, st = c[t], s[t]
        rq, rp = ct * rq - st * rp, a * (st * rq + ct * rp)
        if t > 0 and t % 2 == 0:
            rq = (R * rq + (y[t // 2] - m[t]) - C[t] * rp) / (Q[t] + R)
        m[t] += Q[t] * rq + C[t] * rp
        u[t] = -h * rp
    u[0] *= .5
    return m.T, u.T


def smooth(y, angle, q0, p0, a, b, sigma, h):
    """Return the complete-data conditional means m and u under zero coupling.

    y has shape (B,192) or (B,12,16), angle is (B,384). Other even
    sequence lengths are supported with one measurement every two steps.
    q0,p0,a,b,sigma are length-B vectors (or shared scalars). The sensor
    standard deviation is 4*sigma. h is scalar. b must be strictly positive.
    At sigma=0 the observation y[0] must agree with q0 and all subsequent
    innovation variances must be positive. Outputs are C-order float64
    arrays of shape angle.shape. No input is modified.
    """
    y, angle = np.asarray(y), np.asarray(angle)
    if y.ndim not in (2, 3) or angle.ndim != 2:
        raise ValueError("Expected y[B,T/2] or y[B,cycles,samples], angle[B,T]")
    n, steps = angle.shape
    if steps < 2 or n != y.shape[0] or 2 * np.prod(y.shape[1:]) != steps:
        raise ValueError("Each record needs exactly two angles per observation")
    if np.ndim(h) != 0 or not np.isfinite(h) or h <= 0.:
        raise ValueError("h must be a finite positive scalar")
    vectors = tuple(np.broadcast_to(np.asarray(v, dtype=np.float64), (n,))
                    for v in (q0, p0, a, b, sigma))
    if not all(np.isfinite(v).all() for v in vectors):
        raise ValueError("Initial states and parameters must be finite")
    if np.any(vectors[3] <= 0.) or np.any(vectors[4] < 0.):
        raise ValueError("Expected b > 0 and sigma >= 0")
    m = np.empty((n, steps), dtype=np.float64)
    u = np.empty_like(m)
    for start in range(0, n, _BLOCK):
        sl = slice(start, start + _BLOCK)
        m[sl], u[sl] = _block(y[sl], angle[sl], *(v[sl] for v in vectors), float(h))
    return m, u


def _dense_check(y, angle, q0, p0, a, b, sigma, h, direction):
    """Independent reference. Propagate every unit impulse as its own column."""
    steps = len(angle)
    c, s = np.cos(angle), np.sin(angle)
    rotations = np.stack((c, s, -s, c), axis=1).reshape(steps, 2, 2)
    x = np.zeros((2, steps + 1))
    x[:, 0] = (q0, p0)
    Q = np.empty((steps, steps + 1))
    for t, rotation in enumerate(rotations):
        Q[t] = x[0]
        x[1] *= a
        x[1, t + 1] += b
        x = rotation @ x
    # Drop y0, independent of all innovations, including when sigma is zero.
    L = Q[2::2, 1:]
    K = L @ L.T + (4. * sigma)**2 * np.eye(len(L))
    residual = y[1:] - Q[2::2, 0]
    xi = L.T @ np.linalg.solve(K, residual)
    m = Q[:, 0] + Q[:, 1:] @ xi
    u = -(a * h / b) * xi
    u[0] *= .5

    # Independently vary prescribed deterministic kicks *before* damping.
    # Their log likelihood is quadratic, so the symmetric difference at +/-1
    # gives the derivative at zero without any discretization error.
    force = np.column_stack((direction, -direction))
    state = np.tile(np.array([[q0], [p0]]), (1, force.shape[1]))
    mean = np.empty((steps, force.shape[1]))
    for t, rotation in enumerate(rotations):
        mean[t] = state[0]
        state[1] = a * (state[1] - (h if t else .5 * h) * force[t])
        state = rotation @ state
    error = y[1:, None] - mean[2::2]
    loglike = -.5 * np.sum(error * np.linalg.solve(K, error), axis=0)
    plus, minus = np.split(loglike, 2)
    return m, u, xi, .5 * (plus - minus)


def _data(rng, n, eps):
    h = eps / 32
    gamma = rng.uniform(.035, .35, n)
    force = rng.uniform(.15, 1.4, n)
    delta = rng.uniform(-1.2, 1.2, n)
    clock = rng.uniform(.01, .55, n)
    sigma = rng.uniform(.005, .15, n)
    a = np.exp(-2. * gamma * h)
    b = np.sqrt(force * (-np.expm1(-4. * gamma * h)))
    q0, p0 = rng.standard_normal((2, n))
    angle = (np.pi / 16. + delta[:, None] * h
             + clock[:, None] * np.sqrt(h) * rng.standard_normal((n, 384)))
    xi = rng.standard_normal((n, 384))
    obs = rng.standard_normal((n, 192))
    q, p = q0, p0
    clean = np.empty_like(obs)
    for t in range(384):
        if t % 2 == 0:
            clean[:, t // 2] = q
        z = (q + 1j * (a * p + b * xi[:, t])) * np.exp(-1j * angle[:, t])
        q, p = z.real, z.imag
    return (clean + 4. * sigma[:, None] * obs, angle, q0, p0, a, b, sigma, h), clean


def _verify():
    import json
    from pathlib import Path
    import sys
    import os
    from time import perf_counter

    seed = 1190000000
    rng = np.random.default_rng(seed)
    out = dict(seed=seed, python=sys.version.split()[0], numpy=np.__version__,
               threads={k: os.environ.get(k) for k in
                        ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
               block_size=_BLOCK, checks=[])
    for eps in (.06, .015):
        n = 12
        inputs, clean = _data(rng, n, eps)
        y, angle, q0, p0, a, b, sigma, h = inputs
        # Include an exact sensor and a nearly exact one, plus high noise.
        sigma[:3] = [0., 1.e-4, .9]
        y[:3] = clean[:3] + 4. * sigma[:3, None] * rng.standard_normal((3, 192))
        frozen = tuple(x.copy() for x in inputs[:-1])
        m, u = smooth(*inputs)
        assert all(np.array_equal(i, j) for i, j in zip(frozen, inputs))
        assert m.flags.c_contiguous and u.flags.c_contiguous
        assert np.array_equal(m[:, 0], q0) and (u[:, -2:] == 0.).all()
        assert np.max(np.abs(m[0, ::2] - y[0])) < 1.e-10
        y2 = y.copy()
        y2[1:, 0] += 123.
        angle2 = angle.copy()
        angle2[:, -1] += .7
        m2, u2 = smooth(y2.reshape(n, 12, 16), angle2, *inputs[2:])
        np.testing.assert_array_equal(m2, m)
        np.testing.assert_array_equal(u2, u)
        directions = np.zeros((384, 6))
        directions[[0, 1, 381, 382, 383], np.arange(5)] = 1.
        directions[:, -1] = rng.standard_normal(384)
        err = np.zeros((n, 5))
        for j in range(n):
            ref_m, ref_u, ref_xi, grad = _dense_check(
                *(x[j] for x in inputs[:-1]), h, directions)
            xi = -u[j] * (b[j] / (a[j] * h))
            xi[0] *= 2.
            diff = u[j] @ directions - grad
            err[j] = [np.max(np.abs(m[j] - ref_m)), np.max(np.abs(u[j] - ref_u)),
                      np.max(np.abs(xi - ref_xi)), np.max(np.abs(diff)), abs(diff[0])]
        assert np.isfinite(err).all() and np.max(err) < 1.e-7, err
        names = ("m", "u", "xi", "kick_derivative", "initial_half_kick")
        out["checks"].append(dict(eps=eps, records=n, steps=384,
                                  max_abs_error=dict(zip(names, err.max(0).tolist())),
                                  positive_sigma_max_abs_error=dict(zip(names, err[1:].max(0).tolist()))))

    # Exercise the block boundary, non-contiguous views and mixed input dtypes.
    inputs, _ = _data(rng, 2 * _BLOCK, .06)
    y, angle = inputs[:2]
    indices = np.array([0, _BLOCK - 1, _BLOCK, len(y) - 1])
    trial = (y.astype(np.float32), angle.astype(np.float32), *inputs[2:])
    m, u = smooth(*trial)
    m2, u2 = smooth(*(x[indices] for x in trial[:-1]), trial[-1])
    np.testing.assert_allclose(m[indices], m2, atol=1.e-12, rtol=1.e-12)
    np.testing.assert_allclose(u[indices], u2, atol=1.e-12, rtol=1.e-12)
    m2, u2 = smooth(*(x[::-1] for x in trial[:-1]), trial[-1])
    np.testing.assert_allclose(m[::-1], m2, atol=1.e-12, rtol=1.e-12)
    np.testing.assert_allclose(u[::-1], u2, atol=1.e-12, rtol=1.e-12)
    del m, u, m2, u2, trial
    times = []
    for _ in range(6):
        then = perf_counter()
        smooth(*inputs)
        times.append(perf_counter() - then)
    out.update(timing_batch=len(y), wall_seconds_after_warmup=times[1:],
               median_us_per_record=1.e6 * np.median(times[1:]) / len(y))
    path = Path(__file__).resolve().parent / "results" / "node_smoother_check.json"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(out, ensure_ascii=False, indent=2)
    path.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    _verify()
