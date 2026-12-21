"""Population risks for the ideal two-mode, unit-amplitude, locked denoising task.
Requires Python, NumPy and SciPy. No input files, training or stochastic estimates.
All MSEs are per real coordinate.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import ive, roots_legendre


def risks(sigma, nodes, grid, sds=10.0):
    # Independent Rice radii after de-rotation by the latent phase.
    v, w = roots_legendre(nodes)
    lo, hi = max(0., 1 - sds * sigma), 1 + sds * sigma
    r = (lo + hi) / 2 + (hi - lo) * v / 2
    k = r / sigma**2
    weights = w * (hi - lo) / 2 * k * np.exp(-.5 * ((r - 1) / sigma)**2) * ive(0, k)
    weight = weights[:, None] * weights[None, :]
    def moment(m):
        return ive(np.abs(m), k) / ive(0, k)
    p, t = moment(1), moment(2)
    a, b, d = p[:, None], p[None, :], t[:, None]
    c = d * b
    radial = (2 - a*a - b*b) / 4
    # Gain from projecting onto the residual of the second phasor given the first.
    gain1 = (a*b - c*a)**2 / (1 - c*c) / 4
    gain2 = (d - c*b)**2 / (1 - c*c) / 4
    full_pair = radial - gain1 - gain2

    # delta = arg(y2)-2arg(y1), t = latent phase - arg(y1).
    # Conditional on radii, C_0(delta)/(2*pi) is the density of delta,
    # C_m(delta)/C_0(delta) is the posterior E[exp(i*m*t)].
    # C_m(delta) = sum_l I_{m-2l}(k1)/I_0(k1) I_l(k2)/I_0(k2) exp(i*l*delta).
    freq = np.rint(np.fft.fftfreq(grid) * grid).astype(int)[:, None]
    second = moment(freq).T
    first = [moment(m - 2*freq).T for m in range(3)]
    bayes = np.zeros_like(weight)
    for i in range(nodes):
        if weights[i] < 1e-17:
            continue
        c0, c1, c2 = (np.fft.ifft(first[m][i] * second, axis=-1) * grid for m in range(3))
        p0 = c0.real
        energy = np.divide(abs(c1)**2 + abs(c2)**2, p0, where=p0 > 1e-12,
                           out=np.zeros_like(p0))
        bayes[i] = (2 - energy.mean(axis=-1)) / 4

    def avg(x):
        return float(np.sum(x * weight))
    assert abs(weights.sum() - 1) < 1e-9
    assert avg(radial) >= avg(full_pair) >= avg(bayes) - 1e-10
    return dict(sigma=sigma, rice_mass=float(weights.sum()), radial=avg(radial),
                up_only=avg(radial-gain2), down_only=avg(radial-gain1),
                both=avg(full_pair), bayes=avg(bayes),
                excess_percent=100*(avg(full_pair)/avg(bayes)-1),
                fraction_of_possible_gain=avg(gain1+gain2)/(avg(radial)-avg(bayes)))


if __name__ == "__main__":
    out = []
    for sigma in [.1, .25, .5, 1., 2.]:
        low = risks(sigma, 64, 192)
        high = risks(sigma, 96, 384)
        diff = max(abs(low[name] - high[name]) for name in
                   ("radial", "up_only", "down_only", "both", "bayes"))
        print(high, "max_abs_change", diff)
        out.append(dict(**high, max_abs_change=diff))
    Path(__file__).with_name("oracle.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
