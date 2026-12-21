"""One learnable pair on synthetic real signals. No claim of a full benchmark.
PyTorch only. Run 'python pilot.py' and 'python pilot.py --extra' for all variants.
"""
import json
import math
import sys
from pathlib import Path
import time
import torch
from torch import nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
L, WARM, BATCH, STEPS, TEST = 192, 48, 32, 500, 2048
W = 2 * math.pi / 16
MODES = {"radial": (2, 24, 2), "mlp": (4, 20, 1),
         "up": (2, 17, 4), "down": (2, 17, 4), "both": (2, 13, 6), "joint_B": (4, 11, 6)}
SEEDS = [41, 42, 43]
EXTRA = {"poly": (14, 8, 1), "constant": (0, 0, 0),
         "both_B": (4, 11, 6), "joint": (2, 13, 6)}
MODES.update(EXTRA)


def batch(n, regime, rng):
    # Each latent random walk has innovations with standard deviation .04 radians.
    phase = torch.rand(2, n, 1, generator=rng, device=DEV) * (2 * math.pi)
    slow = .04 * torch.randn(2, n, L, generator=rng, device=DEV).cumsum(2)
    t = torch.arange(L, device=DEV) * W
    a = t + phase[0] + slow[0]
    b = 2*a if regime == 'locked' else 2*(t + slow[1]) + phase[1]
    clean = a.cos() + b.cos()
    return clean + torch.randn(n, L, device=DEV, generator=rng), clean


class Pair(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.logit = nn.Parameter(torch.tensor(math.log(1/3)))
        self.log_gamma = nn.Parameter(torch.full((2,), math.log(.07)))
        self.skip = nn.Parameter(torch.tensor(.2))
        self.register_buffer("n", torch.arange(L).float()[:, None])
        i, h, o = MODES[mode]
        if mode == "constant":
            self.coef = nn.Parameter(torch.tensor([.2, .2, 0., 0., 0., 0.]))
        else:
            self.net = nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))
        if mode == "poly":
            self.register_buffer("pairs", torch.triu_indices(4, 4))

    def poles(self):
        w = self.logit.sigmoid() * math.pi / 2
        return -self.log_gamma.exp() + 1j * torch.stack([w, 2*w])

    def forward(self, x):
        p = self.poles()
        h = (self.n*p).exp() * (2 * (-torch.expm1(p.real)))
        f = torch.fft.fft(x, n=512)[:, :, None] * torch.fft.fft(h, n=512, dim=0)
        z = torch.fft.ifft(f, dim=1)[:, WARM:L]
        if self.mode in ("mlp", "poly"):
            v = torch.cat([z.real, z.imag], -1)
            if self.mode == "poly":
                v = torch.cat([v, v[..., self.pairs[0]] * v[..., self.pairs[1]]], -1)
            y = self.net(v).squeeze(-1)
        else:
            a, b = z.unbind(-1)
            e = z.real.square() + z.imag.square()
            joint = self.mode in ("joint", "joint_B")
            scale = (1e-6 + e.sum(-1)).sqrt()
            d = scale if joint else a.abs() + 1e-3
            inp = e / d.square().unsqueeze(-1) if joint else e
            if self.mode in ("joint_B", "both_B"):
                inv = a.square() * b.conj() / (scale**3)
                inp = torch.cat([inp, torch.view_as_real(inv)], -1)
            if self.mode == "constant":
                g = 2 * torch.tanh(self.coef).expand(*a.shape, 6)
            else:
                g = 2 * torch.tanh(self.net(inp))
            y = (z.real * g[..., :2]).sum(-1)
            if self.mode not in ("radial", "down"):
                y = y + (torch.complex(g[..., 2], g[..., 3]) * a.square() / d).real
            if self.mode not in ("radial", "up"):
                y = y + (torch.complex(g[..., -2], g[..., -1]) * a.conj() * b / d).real
        # One learnable real bypass, no extra projections or free channels.
        return y + self.skip * x[:, WARM:]


@torch.no_grad()
def test(net, regime):
    rng = torch.Generator(device=DEV).manual_seed(123456)
    out = []
    for _ in range(TEST // 128):
        x, clean = batch(128, regime, rng)
        out.append((net(x)-clean[:, WARM:]).square().mean(1))
    return torch.cat(out).mean().item()


def run(mode, regime, seed):
    torch.manual_seed(seed)
    rng = torch.Generator(device=DEV).manual_seed(1000 + seed)
    net = Pair(mode).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=.007)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.0003)
    for _ in range(STEPS):
        x, clean = batch(BATCH, regime, rng)
        mse = (net(x) - clean[:, WARM:]).square().mean()
        opt.zero_grad(set_to_none=True)
        mse.backward()
        opt.step()
        sched.step()
    net.eval()
    p = net.poles().detach().cpu()
    return dict(train=regime, mode=mode, seed=seed, params=sum(a.numel() for a in net.parameters()),
                omega=p.imag[0].item(), gamma=(-p.real).tolist(), skip=net.skip.item(),
                locked=test(net, "locked"), independent=test(net, "independent"))


if __name__ == "__main__":
    torch.set_num_threads(2)
    start = time.perf_counter()
    extra = "--extra" in sys.argv
    path = Path(__file__).with_name("pilot_extra.json" if extra else "pilot.json")
    report = dict(torch=torch.__version__, device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu',
                  length=L, warmup=WARM, train_batch=BATCH, steps=STEPS, test_sequences=TEST,
                  seeds=SEEDS, runs=[])
    for train in ['locked', 'independent']:
        for seed in SEEDS:
            for mode in MODES:
                if (mode in EXTRA) != extra:
                    continue
                row = run(mode, train, seed)
                report["runs"].append(row)
                report["elapsed_sec"] = round(time.perf_counter() - start, 2)
                path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                print(report["elapsed_sec"], train, seed, mode, row["params"],
                      round(row["locked"], 6), round(row["independent"], 6), flush=True)
