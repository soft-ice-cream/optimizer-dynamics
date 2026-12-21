"""Denoising and reverse probability flow on two complex harmonics.

Run with Python, PyTorch, NumPy and SciPy. Outputs go next to this file.
All noise levels are standard deviations per REAL coordinate.
"""
import csv
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import i0e, i1e
from torch import nn


ROOT = Path(__file__).resolve().parent
STEPS, BATCH, TEST = 4000, 512, 16384
LOW, HIGH = .075, 8.
SIGMAS = (.1, .25, .5, 1., 2.)
SEEDS = (41, 42, 43)
MODELS = ("radial", "plain", "resonant")


def sample(n, locked, rng):
    a, b = torch.rand(2, n, generator=rng) * (2 * math.pi)
    if locked:
        b = 2 * a
    return torch.stack([a.cos(), a.sin(), b.cos(), b.sin()], 1)


def features(y):
    x, u, v, w = y.unbind(1)
    r = x*x + u*u
    s = v*v + w*w
    # (conj(y1) y2, y1^2) and Re(y1^2 conj(y2)).
    cross = torch.stack([x*v+u*w, x*w-u*v, x*x-u*u, 2*x*u], 1)
    bis = (x*x-u*u)*v + 2*x*u*w
    return r, s, cross, bis


class Denoiser(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        d_in, d_out = {"radial": (3, 2), "plain": (5, 4), "resonant": (4, 4)}[mode]
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.SiLU(), nn.Linear(64, 64),
                                 nn.SiLU(), nn.Linear(64, d_out))

    def forward(self, y, sigma):
        z = y / torch.sqrt(1 + 2*sigma**2)
        t = sigma.log()
        if self.mode == "plain":
            return self.net(torch.cat([z, t], 1))
        r, s, cross, bis = features(z)
        inp = [r, s, t[:, 0]]
        if self.mode == "resonant":
            inp.append(bis)
        coef = self.net(torch.stack(inp, 1))
        out = z * coef[:, :2].repeat_interleave(2, dim=1)
        if self.mode == "resonant":
            out = out + cross * coef[:, 2:].repeat_interleave(2, dim=1)
        return out


def fit(mode, locked, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(1000 + seed)
    model = Denoiser(mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00015)
    for _ in range(STEPS):
        x = sample(BATCH, locked, rng)
        sigma = LOW * (HIGH / LOW)**torch.rand(BATCH, 1, generator=rng)
        y = x + sigma * torch.randn(BATCH, 4, generator=rng)
        pred = model(y, sigma)
        loss = (((pred-x)**2) * (1 + .05/sigma**2)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
    return model.eval()


@torch.no_grad()
def generate(model, seed, n=8192):
    # VE probability flow in log(sigma), dy/dlog(sigma) = y - D(y).
    # High-end Gaussian matches the data covariance. Heun, then a final denoise.
    rng = torch.Generator().manual_seed(3000 + seed)
    y = math.sqrt(HIGH**2 + .5) * torch.randn(n, 4, generator=rng)
    times = torch.linspace(math.log(HIGH), math.log(LOW), 65)
    for t, t1 in zip(times[:-1], times[1:]):
        h = t1 - t
        f = y - model(y, t.exp().expand(n, 1))
        p = y + h*f
        g = p - model(p, t1.exp().expand(n, 1))
        y = y + .5*h*(f+g)
    y = model(y, torch.full((n, 1), LOW))
    r, s, _, b = features(y)
    return dict(bicoherence=float(b.mean()/torch.sqrt((r*r).mean()*s.mean())),
                radius_mae=float((abs(r.sqrt()-1)+abs(s.sqrt()-1)).mean()/2),
                mean_norm=float(y.mean(0).norm()))


def bayes(y, sigma, locked):
    """Posterior means under independent phases or exact phase locking."""
    z = y.double()
    a = z.reshape(-1, 2, 2).norm(dim=2).clamp_min(1e-12)
    k = (a / sigma**2).numpy()
    c = torch.from_numpy(i1e(k)/i0e(k)) / a
    indep = z * c.repeat_interleave(2, dim=1)
    if not locked:
        return indep, indep
    # One-dimensional periodic quadrature of the exact likelihood.
    phase = torch.arange(512, dtype=torch.float64) * (2*math.pi/512)
    orbit = torch.stack([phase.cos(), phase.sin(), (2*phase).cos(), (2*phase).sin()], 1)
    full = torch.cat([torch.softmax(v @ orbit.T / sigma**2, dim=1) @ orbit
                      for v in z.split(1024)])
    return indep, full


def evaluate(locked, seed):
    rng = torch.Generator().manual_seed(2000 + seed)
    x = sample(TEST, locked, rng)
    noise = torch.randn(TEST, 4, generator=rng)
    tag = "locked" if locked else "independent"
    rows, samples = [], []
    for mode in MODELS:
        model = fit(mode, locked, seed)
        params = sum(v.numel() for v in model.parameters())
        result = generate(model, seed)
        samples.append(dict(data=tag, seed=seed, model=mode, params=params, **result))
        with torch.no_grad():
            for sigma in SIGMAS:
                y = x + sigma * noise
                out = model(y, torch.full((TEST, 1), sigma))
                rows.append(dict(data=tag, seed=seed, model=mode, sigma=sigma,
                                 mse=float(((out-x)**2).mean())))
        print(tag, seed, mode, params, "MSE@0.25", round(rows[-4]["mse"], 6),
              "B", round(result["bicoherence"], 5), flush=True)
    for sigma in SIGMAS:
        radial, full = bayes(x + sigma*noise, sigma, locked)
        for name, out in [("oracle_radial", radial), ("oracle_full", full)]:
            rows.append(dict(data=tag, seed=seed, model=name, sigma=sigma,
                             mse=float(((out-x)**2).mean())))
    return rows, samples


def save(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print("torch", torch.__version__, "numpy", np.__version__, flush=True)
    errors, samples = [], []
    for locked in (True, False):
        for seed in SEEDS:
            a, b = evaluate(locked, seed)
            errors.extend(a)
            samples.extend(b)
            save("denoising.csv", errors)
            save("generation.csv", samples)
