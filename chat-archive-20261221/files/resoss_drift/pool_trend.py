"""Diagnose the historical Digits rule in pool_history.py. CPU only.

Run from the repository root with python -B -W error resoss_drift/pool_trend.py.
No new training. All Digits numbers use only the four archived training modes.
Contrast = Kay minus uniform projected variance. Positive favors uniform.
"""
import csv
import numpy as np
from scipy.integrate import quad
from scipy.linalg import toeplitz

from pool_history import ARCHIVE, K, N, U, W, contrast, project
from pool_window import OUT, save


# Historical plug-in forecast on x[time, path, mode] is the sum of x' A x
# over modes. The lag-1 numerator uses B in the same way (no 1/N).
kernel = contrast(W) - contrast(U)
A = toeplitz(np.r_[kernel[0], kernel[1:] / 2, np.zeros(N - K)]) / N
B = toeplitz(np.r_[0., .5, np.zeros(N - 2)])
I = np.eye(N)
Q = np.linalg.qr(np.polynomial.polynomial.polyvander(np.linspace(-1, 1, N), 2))[0]
PROJECTORS = {name: I - Q[:, :k] @ Q[:, :k].T
              for k, name in enumerate(('raw', 'center', 'linear', 'quadratic'))}
LINEAR = PROJECTORS['linear']
QUAD = PROJECTORS['quadratic']


def prob_negative(matrix, dim):
    """Gaussian probability that the sum of dim independent x' matrix x is < 0.

    For eigenvalues lambda of matrix, the characteristic function at t/2 is
    prod(1 - i*t*lambda)^(-dim/2). Integrate its imaginary part via
    sign(y) = (2/pi) * integral sin(ty/2) / t dt. Overall scale cancels.
    """
    lam = np.linalg.eigvalsh(matrix)
    lam /= np.max(abs(lam))

    def integrand(t):
        z = t * lam
        length = np.exp(-dim / 4 * np.log1p(z*z).sum())
        angle = dim / 2 * np.arctan(z).sum()
        return length * np.sin(angle) / t

    value, error = quad(integrand, 0., np.inf, epsabs=1e-11, epsrel=1e-11)
    assert error < 1e-9
    return .5 - value / np.pi


def white():
    rows = []
    for name, H in PROJECTORS.items():
        # Isotropic Gaussian white noise, independent modes with unit variance.
        # Rotational symmetry in the residual space gives E[rho] exactly.
        rho = np.trace(H @ B) / np.trace(H)
        if name == 'linear':
            np.testing.assert_allclose(rho, -2/N, atol=1e-14)
        for dim in (1, 4):
            row = dict(trend_removed=name, independent_modes=dim, E_rho1=rho,
                       Pr_rho1_negative=prob_negative(H @ B @ H, dim),
                       true_delta_per_mode=kernel[0],
                       E_forecast_per_mode=np.trace(H @ A),
                       Pr_forecast_kay=prob_negative(H @ A @ H, dim))
            rows.append(row)
            print(name, dim, *(round(v, 6) for v in list(row.values())[2:]))
    save('pool_trend_white', rows)


def history(x, H=LINEAR):
    """Residue after projection and the original finite-history contrast."""
    y = np.einsum('ij,jrd->ird', H, x)
    return np.einsum('ird,ij,jrd->r', y, A, y)


def decompose(x, H, M):
    """Unbiased split of mean quadratic score into common path and dispersion.

    For independent paths x_i = mu + eps_i, sum_{i!=j} x_i' M x_j / [P(P-1)]
    estimates mu' M mu. The other component uses the usual P-1 divisor.
    Both M and x here are transformed through H. M need not be positive.
    """
    y = np.einsum('ij,jrd->ird', H, x)
    n = y.shape[1]
    total = np.einsum('ird,ij,jrd->', y, M, y) / n
    z = y - y.mean(1, keepdims=True)
    dispersion = np.einsum('ird,ij,jrd->', z, M, z) / (n-1)
    return total - dispersion, dispersion


def observed(window, exclude=False):
    """Direct across-path contrast for a complete K-epoch window."""
    def variance(w):
        r = np.einsum('i,ird->rd', w, window)
        if not exclude:
            return r.var(0, ddof=1).sum()
        n = len(r)
        sums = ((r - r.mean(0))**2).sum(1)
        return (sums.sum() - n/(n-1)*sums) / (n-2)
    return variance(W) - variance(U)


def compare_folds(r, scores):
    """Disjoint 32 trend paths, one prediction path, 31 target paths per trial.

    Reverse the roles of the two halves. Contrast signs in one split are highly
    dependent. These extra training histories are a diagnostic only.
    """
    out = []
    for fold in (0, 1):
        calibration = np.arange(scores.shape[1]) % 2 == fold
        mean = scores[:N, calibration].mean(1, keepdims=True)
        x = scores[:N, ~calibration]
        future = scores[N:, ~calibration]
        target = observed(future, exclude=True)
        np.testing.assert_allclose(target[0], observed(future[:, 1:]), atol=1.e-15)
        for label, pred in (
            ('linear', history(x)),
            ('quadratic', history(x, QUAD)),
            ('remove_32path_mean', history(x - mean, I)),
            ('remove_32path_mean_then_linear', history(x - mean)),
        ):
            out.append(dict(split=r, calibration_parity=fold, method=label,
                            mean_forecast=pred.mean(), predict_kay=(pred < 0).mean(),
                            mean_target=target.mean(), observed_kay=(target < 0).mean(),
                            hits=((pred < 0) == (target < 0)).mean()))
    return out


def summarize(rows, keys):
    return {k: np.mean([row[k] for row in rows]) for k in keys}


def digits():
    rows, folds = [], []
    for r in range(420, 428):
        with np.load(ARCHIVE / f'branch_0_{r}.npz') as data:
            scores = data['rr_bar'] * np.sqrt(data['l']/2.)
        assert scores.shape == (N + K, 64, 4)
        x = scores[:N]
        pred = history(x)
        _, reference = project(x)
        np.testing.assert_allclose(pred, reference, atol=1.e-15)
        y = observed(scores[N:], exclude=True)
        common, spread = decompose(x, LINEAR, A)
        np.testing.assert_allclose(common + spread, pred.mean(), atol=1.e-15)
        e_common, e_spread = decompose(x, LINEAR, I/N)
        e_remaining, _ = decompose(x, QUAD, I/N)
        common_remaining, _ = decompose(x, QUAD, A)
        rows.append(dict(split=r, predict_kay=(pred < 0).mean(),
                         hits=((pred < 0) == (y < 0)).mean(), observed_kay=(y < 0).mean(),
                         mean_forecast=pred.mean(), common_score=common, stochastic_score=spread,
                         common_score_after_quadratic=common_remaining,
                         common_energy=e_common, stochastic_energy=e_spread,
                         common_energy_after_quadratic=e_remaining,
                         actual_09_24=observed(scores[:K]),
                         actual_17_32=observed(scores[N-K:N]),
                         actual_33_48=observed(scores[N:])))
        folds.extend(compare_folds(r, scores))
    # Verify reproduction of archived 64-path leave-one-out history results.
    old = OUT / 'pool_history.csv'
    if old.exists():
        with old.open(encoding='utf-8') as f:
            refs = {int(t['r']): t for t in csv.DictReader(f) if t['task'] == 'Digits'}
        for row in rows:
            ref = refs[row['split']]
            for a, b in [('predict_kay', 'predict_kay'), ('hits', 'full_rule'),
                         ('observed_kay', 'observed_kay_better')]:
                assert row[a] == float(ref[b])
    averages = summarize(rows, list(rows[0])[1:])
    save('pool_trend_digits', rows + [dict(split='mean', **averages)])
    save('pool_trend_folds', folds)
    methods = list(dict.fromkeys(row['method'] for row in folds))
    summary = [dict(method=method, **summarize(
        [t for t in folds if t['method'] == method], list(folds[0])[3:]))
        for method in methods]
    save('pool_trend_summary', summary)
    print('Digits 8 splits')
    for name, value in averages.items():
        print(name, f'{value:.8g}')
    print('Common path score / total',
          averages['common_score'] / averages['mean_forecast'])
    print('Quadratic fraction of common residual energy',
          1 - averages['common_energy_after_quadratic'] / averages['common_energy'])
    for row in summary:
        print(row['method'], *(f'{v:.7g}' for v in list(row.values())[1:]))


if __name__ == '__main__':
    white()
    digits()
