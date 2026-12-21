"""Follow-up stress test. The latent class is never given to the learned estimator."""
import json
import time
from pathlib import Path
import torch
from pilot import Pair, DEV, SEEDS, BATCH, STEPS, WARM, L, MODES, batch, test

# Two energies + instantaneous real/imaginary B + cumulative real/imaginary B.
MODES["history_B"] = (6, 9, 6)
TYPES = ["radial", "poly", "both", "both_B", "history_B"]


class History(Pair):
    def __init__(self):
        super().__init__("history_B")

    def forward(self, x):
        p = self.poles()
        h = (self.n*p).exp() * (2 * (-torch.expm1(p.real)))
        f = torch.fft.fft(x, n=512)[:, :, None] * torch.fft.fft(h, n=512, dim=0)
        z = torch.fft.ifft(f, dim=1)[:, WARM:L]
        a, b = z.unbind(-1)
        e = z.real.square() + z.imag.square()
        scale = (1e-6 + e.sum(-1)).sqrt()
        d = a.abs() + 1e-3
        inv = torch.view_as_real(a.square() * b.conj() / (scale**3))
        past = inv.cumsum(1) / (self.n[:L-WARM] + 1.)
        inp = torch.cat([e, inv, past], -1)
        g = 2 * torch.tanh(self.net(inp))
        y = (z.real * g[..., :2]).sum(-1)
        y = y + (torch.complex(g[..., 2], g[..., 3]) * a.square() / d).real
        y = y + (torch.complex(g[..., -2], g[..., -1]) * a.conj() * b / d).real
        return y + self.skip * x[:, WARM:]


def run(mode, seed):
    torch.manual_seed(seed)
    net = (History() if mode == "history_B" else Pair(mode)).to(DEV)
    rng = torch.Generator(device=DEV).manual_seed(1000 + seed)
    opt = torch.optim.Adam(net.parameters(), lr=.007)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.0003)
    for _ in range(STEPS):
        locked = batch(BATCH//2, 'locked', rng)
        other = batch(BATCH//2, 'independent', rng)
        x, clean = [torch.cat(parts) for parts in zip(locked, other)]
        loss = (net(x) - clean[:, WARM:]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return dict(train='mixed', mode=mode, seed=seed, params=sum(v.numel() for v in net.parameters()),
                locked=test(net, "locked"), independent=test(net, "independent"))


if __name__ == "__main__":
    torch.set_num_threads(2)
    start = time.perf_counter()
    path = Path(__file__).with_name("mixture.json")
    report = dict(torch=torch.__version__, device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu',
                  runs=[], means={})
    for mode in TYPES:
        group = [run(mode, seed) for seed in SEEDS]
        report["runs"].extend(group)
        means = {key: sum(r[key] for r in group)/len(group) for key in ["locked", "independent"]}
        means["average"] = .5*(means["locked"] + means["independent"])
        report["means"][mode] = means
        report["elapsed_sec"] = round(time.perf_counter() - start, 2)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(mode, means, flush=True)
