"""Analytical benchmark for conditional use of a 1:2 phase relationship.
This is a specified observation experiment, not a trained waveform model.
Run with Python, NumPy and SciPy. No data files or GPU required.
"""
from pathlib import Path
import csv
import math

from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit, gammaln
import numpy as np

V = .04 ** 2
EPS = .01
H = 64


def expected(n, noise, log_cost, locked):
    # Q = sum of squared noisy, unwrapped relative-phase innovations.
    # Q / S follows chi-square(n). Use log-density to integrate both risks.
    sl, si = noise ** 2, noise ** 2 + 8 * V
    s = sl if locked else si
    log_scale = .5 * n * math.log(si / sl)
    coeff = .5 * s * (1/sl - 1/si)
    k = n / 2
    def integrand(t):
        if t <= 0:
            return 0.
        # t = Q/(2*S) follows Gamma(n/2, rate=1).
        mass = math.exp((k-1) * math.log(t) - t - gammaln(k))
        logits = log_scale - coeff * (2*t) - log_cost
        return mass * float(expit(-logits if locked else logits)) ** 2
    return (quad(integrand, 0, k, epsabs=1e-12)[0]
            + quad(integrand, k, math.inf, epsabs=1e-12)[0])


def calculate(n, noise):
    # Minimize equal-prior mean risk under a relative excess risk cap on
    # independent signals. Never sharpen toward the coupled branch beyond Bayes.
    cap = lambda z: expected(n, noise, z, False) - EPS
    log_cost = 0. if cap(0.) <= 0 else brentq(cap, 0., 32., xtol=1e-12)
    rl = expected(n, noise, log_cost, True)
    ri = 1. + expected(n, noise, log_cost, False)
    assert ri <= 1 + EPS + 1e-9
    assert .5 * (rl + ri) <= 1 - math.sqrt(EPS) + EPS + 1e-9
    return dict(phase_noise_sd=noise, increments=n, cost=math.exp(log_cost),
                locked_risk_ratio=rl, independent_risk_ratio=ri,
                balanced_risk_ratio=.5 * (rl + ri),
                unconstrained_independent_ratio=1 + expected(n, noise, 0., False))


def verify(n, noise, row):
    """Direct simulation of predictions and complex targets; no future target used."""
    rng = np.random.default_rng(12345)
    size = 250_000
    xi, zeta = rng.normal(size=(2, size)) * np.sqrt(H * V)
    # Remove known rotation and last value of the second harmonic.
    m0, m1 = np.exp(-2*V*H), np.exp(2j*xi)
    sl, si = noise**2, noise**2 + 8*V
    for lab, var, goal in [('locked', sl, m1), ('independent', si, np.exp(2j*zeta))]:
        q = var * rng.chisquare(n, size)
        a = expit(.5*n*math.log(si/sl) - .5*q*(1/sl-1/si) - math.log(row['cost']))
        y = m0 + a*(m1-m0)
        obs = float(np.mean(np.abs(y-goal)**2) / (1-np.exp(-4*V*H)))
        err = abs(obs - row[lab+'_risk_ratio'])
        print(lab, 'simulation', obs, 'abs discrepancy', err)
        assert err < .012


if __name__ == '__main__':
    rows = [calculate(n, sd) for sd in [.08, .16, .32] for n in [4, 16, 64, 128, 256]]
    with Path(__file__).with_name("ideal_gate.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('n | noise | cost | risk ratios (locked, independent, balanced) | unconstrained independent')
    for r in rows:
        print('{increments:3} {phase_noise_sd:.2f} {cost:6.3f} {locked_risk_ratio:.5f} '
              '{independent_risk_ratio:.5f} {balanced_risk_ratio:.5f} '
              '{unconstrained_independent_ratio:.5f}'.format(**r))
        if r["increments"] == 64 and r["phase_noise_sd"] == .16:
            verify(64, .16, r)
