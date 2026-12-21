"""Exact projected conditional covariances for a single null oscillator."""
import numpy as np

_CYCLES, _S = 12, 32
_STEPS = _CYCLES * _S
_D = 2 * _CYCLES
_D2 = 2 * _D
_BLOCK = 256

_phase = 2. * np.pi * np.arange(_S) / _S
_basis = np.sqrt(2.) * np.column_stack((np.cos(_phase), -np.sin(_phase)))
R = np.kron(np.eye(_CYCLES), _basis)
R.flags.writeable = False
_alpha = np.ones(_STEPS)
_alpha[0], _alpha[-2:] = .5, 0.
_D0 = (_alpha[:, None] * R).T @ (_alpha[:, None] * R)
# Internally use (Xcos,Xsin,Lcos,Lsin) for each cycle, then regroup X and L.
_idx = np.arange(_D2).reshape(_CYCLES, 4)
_ORDER = np.r_[_idx[:, :2].ravel(), _idx[:, 2:].ravel()]


def _block(angle, a, b, sigma, h):
    """Orthogonalized conditional factors and period-wise Gram sums."""
    n = angle.shape[0]
    ct = np.array(angle.T, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(ct).all():
        raise ValueError("Angles must be finite")
    st = np.sin(ct)
    np.cos(ct, out=ct)
    obs = (4. * sigma)**2
    b2 = b * b
    force = -a * h / b

    # After centering, q=Q*z1 and p=k*z1+W*z2 with independent unit
    # Gaussians. J1,J2 are the coefficients of the same two variables in
    # the projected prefix. The remaining independent factors go into C.
    Q = k = W = np.zeros(n)
    J1 = np.zeros((_D2, n))
    J2 = np.zeros_like(J1)
    C = np.zeros((n, _D2, _D2))
    factors = np.empty((_S + 2, _D2, n))
    for period in range(_CYCLES):
        end = 4 * (period + 1)
        x = slice(end - 4, end - 2)
        l = slice(end - 2, end)
        j1, j2 = J1[:end], J2[:end]
        for r in range(_S):
            t = period * _S + r
            c, s = ct[t], st[t]
            basis = _basis[r, :, None]
            if t % 2 == 0:
                shrink = np.sqrt(np.divide(obs, Q * Q + obs,
                                           out=np.ones_like(Q), where=Q > 0.))
                Q, k = shrink * Q, shrink * k
                j1 *= shrink
            j1[x] += basis * (Q / _S)
            # Rotate (z2,xi) into a momentum innovation and an independent
            # orthogonal component. Only the latter is now fully resolved.
            aw = a * W
            g = np.sqrt(aw * aw + b2)
            d, e = aw / g, b / g
            kick = basis * (_alpha[t] * force)
            factors[r, :end] = -e * j2
            factors[r, l] += d * kick
            j2 *= d
            j2[l] += e * kick

            # Rotate the two remaining normals to align with q_next. The
            # normalized coefficients stay bounded even for tiny sin(angle).
            ak = a * k
            u, v = c * Q + s * ak, s * g
            w, z = c * ak - s * Q, c * g
            Q = np.sqrt(u * u + v * v)
            pos = Q > 0.
            co = np.divide(u, Q, out=np.ones_like(Q), where=pos)
            si = np.divide(v, Q, out=np.zeros_like(Q), where=pos)
            k, W = co * w + si * z, co * z - si * w
            j1[:], j2[:] = co * j1 + si * j2, co * j2 - si * j1

        size = _S
        if period == _CYCLES - 1:
            factors[_S] = J1
            factors[_S + 1] = J2
            size += 2
        B = np.ascontiguousarray(factors[:size, :end].transpose(2, 1, 0))
        C[:, :end, :end] += B @ B.transpose(0, 2, 1)
    return C[:, _ORDER[:, None], _ORDER]


def moments(angle, a, b, sigma, h):
    """Return (C,D) for the null model given the parameters and observation.

    angle[B,384], a[B], b[B]>0, sigma[B]>=0 and scalar h>0 follow
    node_smoother.smooth. Shared scalar parameters are accepted.
    C[B,48,48] is Cov([R.T @ q / 32, R.T @ u] | Y, parameters, angles, x0).
    D[B,24,24] is R.T @ diag(c**2) @ R. Within X and L, coordinates
    alternate cosine and negative sine. The first kick is halved, with
    the last two kicks excluded. C and D are independent of Y and x0.
    """
    angle = np.asarray(angle)
    if angle.ndim != 2 or angle.shape[1] != _STEPS:
        raise ValueError("Expected angle[B,384]")
    if np.ndim(h) != 0 or not np.isfinite(h) or h <= 0.:
        raise ValueError("h must be a finite positive scalar")
    h = float(h)
    n = len(angle)
    a, b, sigma = (np.broadcast_to(np.asarray(x, dtype=np.float64), (n,))
                   for x in (a, b, sigma))
    if not all(np.isfinite(x).all() for x in (a, b, sigma)):
        raise ValueError("Parameters must be finite")
    if np.any(b <= 0.) or np.any(sigma < 0.):
        raise ValueError("Expected b > 0 and sigma >= 0")
    C = np.empty((n, _D2, _D2))
    D = np.empty((n, _D, _D))
    for start in range(0, n, _BLOCK):
        i = slice(start, start + _BLOCK)
        C[i] = _block(angle[i], a[i], b[i], sigma[i], h)
        np.multiply(((a[i] * h / b[i])**2)[:, None, None], _D0, out=D[i])
    return C, D


def jacobian_blocks(angle, a, h):
    """Optional likelihood diagnostic for a noncausal projected dynamics.

    Return diagonal 2x2 period blocks of H=R.T @ B @ diag(c) @ R / 32,
    where B maps unit thermal innovations to q. Shape [batch,12,2,2].
    For a pair i,j, add 2*sum(H_i*H_j.swapaxes(-1,-2)) to the negative
    Hessian if normalizing the *projected* dynamics. No such correction
    applies to the causal, unprojected physical model.
    """
    angle = np.asarray(angle)
    if angle.ndim != 2 or angle.shape[1] != _STEPS:
        raise ValueError("Expected angle[B,384]")
    if np.ndim(h) != 0 or not np.isfinite(h) or h <= 0.:
        raise ValueError("h must be a finite positive scalar")
    a = np.broadcast_to(np.asarray(a, dtype=np.float64), (len(angle),))
    if not np.isfinite(a).all():
        raise ValueError("a must be finite")
    out = np.zeros((len(angle), _CYCLES, 2, 2))
    weights = _alpha.reshape(_CYCLES, _S)
    for start in range(0, len(angle), _BLOCK):
        i = slice(start, start + _BLOCK)
        n = len(angle[i])
        ct = np.array(angle[i].reshape(n, _CYCLES, _S).transpose(2, 0, 1),
                      dtype=np.float64, order="C", copy=True)
        if not np.isfinite(ct).all():
            raise ValueError("Angles must be finite")
        st = np.sin(ct)
        np.cos(ct, out=ct)
        q = p = np.zeros((n, _CYCLES, 2))
        aa = a[i, None, None]
        for r in range(_S):
            out[i] += _basis[r, :, None] * q[:, :, None, :]
            if r == _S - 1:
                break
            p = aa * (p + (float(h) * weights[:, r, None]) * _basis[r])
            c, s = ct[r, :, :, None], st[r, :, :, None]
            q, p = c * q + s * p, c * p - s * q
    out /= _S
    return out


def _dense(angle, a, b, sigma, h):
    """Independent impulse response, Gaussian conditioning and full Jacobian."""
    q = np.empty((384, 384))
    z = np.zeros(384, dtype=np.complex128)
    for t, rotation in enumerate(np.exp(-1j * angle)):
        q[t] = z.real
        p = a * z.imag
        p[t] += b
        z = (z.real + 1j * p) * rotation
    # Construct both projected coordinates afresh using complex harmonics.
    carrier = np.sqrt(2.) * np.exp(-2j * np.pi * np.arange(32) / 32)
    T = np.zeros((24, 384))
    for i in range(12):
        T[2*i, 32*i:32*(i+1)] = carrier.real
        T[2*i+1, 32*i:32*(i+1)] = carrier.imag
    coeff = np.full(384, a * h / b)
    coeff[0] *= .5
    coeff[-2:] = 0.
    F = np.vstack((T @ q / 32., -T * coeff))
    prior = F @ F.T
    L = q[2::2]  # row zero vanishes
    if sigma > 0.:
        V = L @ L.T + (4. * sigma)**2 * np.eye(len(L))
        K = F @ L.T
        C = prior - K @ np.linalg.solve(V, K.T)
    else:
        # A noiseless observation fixes the component along the row space.
        _, s, v = np.linalg.svd(L, full_matrices=False)
        W = v[s > np.max(s) * max(L.shape) * np.finfo(float).eps]
        residual = F - (F @ W.T) @ W
        C = residual @ residual.T
    H = -prior[:24, 24:]
    blocks = np.array([H[i:i+2, i:i+2] for i in range(0, 24, 2)])
    Pq = T.T @ F[:24]
    return C, prior, blocks, Pq, coeff


def _sample(rng, n, eps):
    h = eps / 32
    gamma = rng.uniform(.055, .22, n)
    force = rng.uniform(.18, .75, n)
    omega = rng.uniform(-1.3, 1.3, n)
    clock = rng.uniform(.5, 1.75, n)
    sigma = rng.uniform(.018, .16, n)
    a = np.exp(-2. * gamma * h)
    b = np.sqrt(-force * np.expm1(-4. * gamma * h))
    angle = (2. * np.pi / 32 + omega[:, None] * h
             + np.sqrt(h) * clock[:, None] * rng.standard_normal((n, 384)))
    return angle, a, b, sigma, h


def _observed_check(seed, eps):
    """Two nodes, fixed hidden variables, one edge. Differentiate the
    marginal observation density of the implicit projected model directly.
    """
    from node_smoother import smooth
    rng = np.random.default_rng(seed)
    theta, a, b, sigma, h = _sample(rng, 2, eps)
    q0, p0 = rng.normal(size=(2, 2))
    # Each q-path is affine in the uncoupled innovations.
    base = np.empty((2, 384))
    kernel = np.empty((2, 384, 384))
    for i in range(2):
        z = np.zeros(385, dtype=complex)
        z[0] = q0[i] + 1j * p0[i]
        for t, rotation in enumerate(np.exp(-1j * theta[i])):
            base[i, t], kernel[i, t] = z[0].real, z[1:].real
            p = a[i] * z.imag
            p[t+1] += b[i]
            z = (z.real + 1j * p) * rotation
    L, M, d = np.zeros((384, 768)), np.zeros((768, 768)), np.empty(768)
    P = R @ R.T / 32.
    for i in range(2):
        z = slice(384*i, 384*(i+1))
        other = slice(384*(1-i), 384*(2-i))
        L[192*i:192*(i+1), z] = kernel[i, ::2]
        gain = ((a[i] * h / b[i]) * _alpha)[:, None] * P
        M[z, other] = gain @ kernel[1-i]
        d[z] = gain @ base[1-i]
    noise = np.repeat(4. * sigma, 192)
    residual = L @ rng.normal(size=768) + noise * rng.normal(size=384)
    y = base[:, ::2] + residual.reshape(2, 192)
    # With zeta=(I+lam*M)xi+lam*d standard normal, integrate xi out
    # directly. This computation never inserts a Jacobian by hand.
    def logpdf(lam):
        O = np.linalg.solve((np.eye(768) + lam * M).T, L.T).T
        K = O @ O.T + np.diag(noise**2)
        err = residual + lam * (O @ d)
        sign, logdet = np.linalg.slogdet(K)
        assert sign > 0.
        return -.5 * (logdet + err @ np.linalg.solve(K, err))
    center = logpdf(0.)
    def deriv(step):
        left, right = logpdf(-step), logpdf(step)
        return np.array([(right-left)/(2.*step), (2.*center-right-left)/step**2])
    d1, d2, d3 = deriv(.08), deriv(.04), deriv(.02)
    direct = (64. * d3 - 20. * d2 + d1) / 45.
    m, u = smooth(y, theta, q0, p0, a, b, sigma, h)
    mu = np.column_stack((m @ R / 32., u @ R))
    C, D = moments(theta, a, b, sigma, h)
    J = np.roll(np.eye(48), 24, axis=0)
    A = -J @ C @ J
    A[:, :24, :24] += D
    score = mu[0] @ J @ mu[1]
    neg_hess = (mu[1] @ A[0] @ mu[1] + mu[0] @ A[1] @ mu[0]
                - np.trace(A[0] @ J @ A[1] @ J))
    blocks = jacobian_blocks(theta, a, h)
    extra = 2. * np.sum(blocks[0] * blocks[1].transpose(0, 2, 1))
    assert abs(score-direct[0]) < 1.e-7
    assert abs(neg_hess+extra-direct[1]) < 1.e-7
    return dict(seed=seed, direct_score=direct[0], node_score=score,
                direct_negative_hessian=direct[1], without_logdet=neg_hess,
                adjustment=extra, with_logdet=neg_hess+extra,
                abs_error=abs(neg_hess+extra-direct[1]))


def _verify():
    import json
    from pathlib import Path
    import sys
    import os
    from time import perf_counter

    seed = 1210000000
    rng = np.random.default_rng(seed)
    out = dict(seed=seed, python=sys.version.split()[0], numpy=np.__version__,
               threads={k: os.environ.get(k) for k in
                        ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
               block_size=_BLOCK, checks=[])
    for eps in (.06, .015):
        n = 16
        params = _sample(rng, n, eps)
        angle, a, b, sigma, h = params
        sigma[:4] = [0., 1.e-4, .9, 0.]
        angle[3] = 0.
        angle[4] = np.pi / 16.
        angle[5, 0] = 0.
        angle[6, 0] = 1.e-14
        frozen = tuple(x.copy() for x in params[:-1])
        C, D = moments(*params)
        H = jacobian_blocks(angle, a, h)
        assert all(np.array_equal(j, k) for j, k in zip(frozen, params))
        assert C.flags.c_contiguous and D.flags.c_contiguous
        err = np.zeros((n, 4))
        dense_edge = []
        edge_from_blocks = []
        eig_prior_minus_post = []
        for j in range(n):
            ref, prior, HH, Pq, diag = _dense(*(x[j] for x in params[:-1]), h)
            err[j] = [np.max(np.abs(C[j] - ref)),
                      np.max(np.abs(C[j, :24, 24:] - ref[:24, 24:])),
                      np.max(np.abs(D[j] - prior[24:, 24:])),
                      np.max(np.abs(H[j] - HH))]
            eig_prior_minus_post.append(np.linalg.eigvalsh(prior - C[j])[0])
            if j % 2 == 0:
                P1, d1 = Pq, diag
            else:
                M12, M21 = d1[:, None] * Pq, diag[:, None] * P1
                dense_edge.append(2. * np.sum(M12 * M21.T))
                edge_from_blocks.append(2. * np.sum(H[j-1] * H[j].transpose(0, 2, 1)))
        # Check the sign and factor of two independently by differentiating
        # log|det(I+kappa*M)| using a symmetric Richardson extrapolation.
        product = M12 @ M21
        def det_curvature(step):
            sign, value = np.linalg.slogdet(np.eye(len(product)) - step**2 * product)
            assert sign > 0
            return -2. * value / step**2
        fd = (4. * det_curvature(.25) - det_curvature(.5)) / 3.
        det_error = abs(fd - edge_from_blocks[-1])
        edge_error = np.max(np.abs(np.subtract(dense_edge, edge_from_blocks)))
        eig_min = np.min(np.linalg.eigvalsh(C))
        sym_error = np.max(np.abs(C - C.transpose(0, 2, 1)))
        assert np.isfinite(err).all() and np.max(err) < 1.e-8, err
        assert min(eig_prior_minus_post) > -1.e-10 and eig_min > -1.e-10
        assert sym_error < 1.e-12 and edge_error < 1.e-12 and det_error < 1.e-8
        # Independent random pairs from the standard node-prior ranges.
        th, a2, _, _, _ = _sample(rng, 2048, eps)
        blocks = jacobian_blocks(th, a2, h)
        extra = 2. * np.sum(blocks[::2] * blocks[1::2].swapaxes(-1, -2), axis=(1, 2, 3))
        names = ("C", "C_XL", "D", "jacobian_blocks")
        out["checks"].append(
            dict(eps=eps, records=n, max_abs_error=dict(zip(names, err.max(0).tolist())),
                 min_eigenvalue_C=eig_min, min_eigenvalue_prior_minus_C=min(eig_prior_minus_post),
                 symmetry_error=sym_error, jacobian_edge_error=edge_error,
                 negative_logdet_derivative_error=det_error,
                 independent_pairs=len(extra),
                 edge_adjustment_q05_q50_q95=np.quantile(extra, [.05, .5, .95]).tolist(),
                 observed_pair=_observed_check(seed + 10 + len(out["checks"]), eps)))
    params = _sample(rng, 2 * _BLOCK, .06)
    th, a, b, sigma, h = params
    mixed = (th.astype(np.float32), a, b, sigma, h)
    C, D = moments(*mixed)
    H = jacobian_blocks(mixed[0], a, h)
    rx = tuple(x[::-1] for x in mixed[:-1])
    C2, D2 = moments(*rx, h)
    H2 = jacobian_blocks(rx[0], rx[1], h)
    for x, y in ((C, C2), (D, D2), (H, H2)):
        np.testing.assert_allclose(x[::-1], y, rtol=1.e-12, atol=1.e-12)
    del C, D, H, C2, D2, H2, x, y
    timing = []
    for _ in range(6):
        start = perf_counter()
        moments(*params)
        mid = perf_counter()
        jacobian_blocks(th, a, h)
        end = perf_counter()
        timing.append((mid - start, end - mid))
    out.update(timing_batch=len(th), seconds_moments_and_blocks=timing[1:],
               median_us_per_record=(1.e6 * np.median(timing[1:], axis=0) / len(th)).tolist())
    path = Path(__file__).resolve().parent / "results" / "node_curvature_check.json"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(out, ensure_ascii=False, indent=2)
    path.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    _verify()
