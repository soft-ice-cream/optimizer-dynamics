"""Deterministic checks for the ResOSS review. Requires PyTorch, no downloaded data."""
import json
import math
from pathlib import Path

import torch

PI = math.pi
EPS = 1e-3


def linear_fft(x, lam, b):
    """Real x [batch,time], complex poles [modes], zero history. Returns [batch,time,modes]."""
    length = x.size(1)
    nfft = 1 << (2 * length - 2).bit_length()
    n = torch.arange(length, device=x.device, dtype=x.dtype)
    h = (n[:, None] * torch.log(lam)).exp() * b
    y = torch.fft.fft(x, n=nfft, dim=1)[:, :, None] * torch.fft.fft(h, n=nfft, dim=0)
    return torch.fft.ifft(y, dim=1)[:, :length, :]


def linear_recur(x, lam, b):
    z, out = torch.zeros_like(lam), []
    for u in x.unbind(dim=1):
        z = lam * z + b * u[:, None]
        out.append(z)
    return torch.stack(out, dim=1)


def resonance(z, joint=False):
    a, b = z.unbind(-1)
    d = (EPS**2 + a.abs()**2 + b.abs()**2).sqrt() if joint else a.abs() + EPS
    return torch.stack([a.conj() * b / d, a.square() / d], -1)


def block(z):
    # Concrete bounded energy gates with fixed weights for a differentiable test.
    a, b = z.abs().square().unbind(-1)
    rad = torch.stack((a - b, a + b), -1).sigmoid()
    g = torch.complex(rad, rad.flip(-1))
    return z * rad + g * resonance(z)


def grad_check(dtype, length):
    torch.manual_seed(17)
    x = torch.randn(4, length, dtype=dtype, requires_grad=True)
    gamma = torch.tensor([.04, .08], dtype=dtype, requires_grad=True)
    omega = torch.tensor(.37, dtype=dtype, requires_grad=True)
    b = torch.tensor([.08, .14], dtype=dtype, requires_grad=True)
    target = torch.randn(4, length, dtype=dtype)
    def run(fun):
        lam = torch.exp(torch.complex(-gamma, torch.stack((omega, 2 * omega))))
        y = x + block(fun(x, lam, b)).real.sum(-1)
        loss = (y - target).square().mean()
        return (y.detach(), *torch.autograd.grad(loss, (x, gamma, omega, b)))
    ref, fft = run(linear_recur), run(linear_fft)
    result = {}
    for key, a, bval in zip(('output', 'grad_x', 'grad_gamma', 'grad_omega', 'grad_b'), ref, fft):
        result[key] = {'max_abs': (a - bval).abs().max().item(),
                       'relative_l2': ((a - bval).norm() / a.norm().clamp_min(1e-15)).item()}
    return result


def structural():
    torch.manual_seed(18)
    x = torch.randn(4, 96, dtype=torch.double)
    w = torch.tensor([.39, .78], dtype=torch.double)
    lam, b = .96 * (1j * w).exp(), torch.tensor([.08, .08], dtype=x.dtype)
    shift = lambda t: torch.cat((torch.zeros_like(t[:, :7]), t[:, :-7]), 1)
    z = linear_fft(x, lam, b)
    zs = linear_fft(shift(x), lam, b)
    rot = torch.exp(1j * w * .71)
    def rel(u, v):
        return ((u - v).norm() / v.norm()).item()
    a = torch.zeros(2, dtype=torch.double, requires_grad=True)
    bad = a.prod() / (a.square().sum().sqrt() + EPS)
    good = a.prod() / (a.square().sum() + EPS**2).sqrt()
    return {
        "shift_relative": rel(zs, shift(z)),
        "shift_as_rotation_relative_plus": rel(zs, z * torch.exp(7j * w)),
        "shift_as_rotation_relative_minus": rel(zs, z * torch.exp(-7j * w)),
        "weighted_rotation_relative_block": rel(block(z * rot), block(z) * rot),
        "pointwise_glu_shift_relative": rel(zs.real * zs.imag.sigmoid(), shift(z.real * z.imag.sigmoid())),
        "triad_sqrt_raw_grad_finite_at_origin": torch.autograd.grad(bad, a)[0].isfinite().all().item(),
        "triad_sqrt_regularized_grad_finite_at_origin": torch.autograd.grad(good, a)[0].isfinite().all().item(),
        "fp32_exp_minus_1e-9": torch.tensor(-1e-9, dtype=torch.float32).exp().item(),
        "difference_ratios_r1": {
            "R=" + str(R): [float(resonance(torch.tensor([1e-5, R], dtype=torch.complex128), joint)[0].abs() / 1e-5)
                             for joint in (False, True)] for R in [1, 10, 100]
        }
    }


@torch.no_grad()
def phase_trial(snr_db, seed=2026, count=4096):
    # A matched-frequency diagnostic on real waveforms, not an optimization benchmark.
    rng = torch.Generator().manual_seed(seed)
    dtype, length = torch.double, 256
    s = torch.arange(count) % 2 * 2 - 1
    w = torch.tensor([2 * PI / 16, 4 * PI / 16], dtype=dtype)
    n = torch.arange(length, dtype=dtype)
    phi = 2 * PI * torch.rand(count, 1, dtype=dtype, generator=rng)
    theta = n * w[0] + phi
    noise = torch.randn(count, length, dtype=dtype, generator=rng)
    x = theta.cos() + (2 * theta + s[:, None].double() * (PI / 2)).cos()
    x += noise * 10.**(-snr_db / 20.)
    # Both the periodic DFT and the causal bank are given the true frequencies.
    def spectral_pair(xin):
        return 2 * (xin.to(torch.complex128) @ torch.exp(-1j * n[:, None] * w)) / length
    dft = spectral_pair(x)
    rho = .96
    z = linear_fft(x, rho * torch.exp(1j * w), 2 * (1 - rho))[:, 64:]
    a, b = z.unbind(-1)
    def score(value):
        return ((s * value > 0).double() + .5 * (value == 0).double()).mean().item()
    def contrast(joint):
        r = resonance(z, joint)[..., 1]
        # Added invariant head. This is NOT just the proposed linear real readout.
        return ((b + 1j * r).abs().square() - (b - 1j * r).abs().square()).mean(-1)
    return {
        "N": count, "snr_db": snr_db,
        "third_moment": score(x.pow(3).mean(1)),
        "third_moment_lag4": score(-(x.square() * x.roll(4, 1)).mean(1)),
        "dft_imag": score(-(dft[:, 0].square() * dft[:, 1].conj()).imag),
        "filtered_raw_imag": score(-(a.square() * b.conj()).imag.mean(1)),
        "original_r2_plus_energy_head": score(contrast(False)),
        "joint_r2_plus_energy_head": score(contrast(True)),
        "energy_change_under_sign_flip": (z.abs().square() - linear_fft(-x, rho * torch.exp(1j * w),
                                                   2 * (1 - rho))[:, 64:].abs().square()).abs().max().item(),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    report = {"torch": torch.__version__, "device": "cpu", "epsilon": EPS,
              "checks": {f"{dtype}/{length}": grad_check(dtype, length)
                         for dtype in [torch.float64, torch.float32] for length in [257, 2048]},
              "structure": structural(), "examples": [phase_trial(db) for db in [0, -10, -15]]}
    path = Path(__file__).with_name("checks.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)
    print(report['structure'])
    for k, v in report["checks"].items():
        print(k, max(r['max_abs'] for r in v.values()), max(r['relative_l2'] for r in v.values()))
    for row in report["examples"]:
        print(row)
