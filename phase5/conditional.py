"""Branch only after a shared step 35. No forecasts, controls, or fitted features.

Rows are (suffix, step): 0 for steps 34 and 35, then 1 and 2 for 36..48.
All measurements are on the same independently augmented 200-image readout.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torchvision.datasets import CIFAR10

import train as model
from phase1.run import B, N, groups
from phase1.cpu import restore, snapshot, step
from phase3.run import Tiny, flat, rate

SEEDS = range(7401, 7409)
ROWS = [(0, 34), (0, 35)] + [(i, t) for i in (1, 2) for t in range(36, 49)]


def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def rand(k):
    return torch.Generator(device="cpu").manual_seed(k)


def indices(pool, count, key):
    pos = torch.randperm(len(pool), generator=rand(key))[:count*B]
    return pool[pos]


def split35(pool, key):
    # Keep the original relative order of every unused index. Conditional on the
    # selected batch, the two later permutations therefore share no random tail.
    pos = torch.randperm(len(pool), generator=rand(key))[:B]
    keep = torch.ones(len(pool), dtype=torch.bool)
    keep[pos] = False
    return pool[pos], pool[keep]


def tags(state):
    return [digest(flat(part)) for part in state]


def run(seed, arm, device, cpu_batch, smoke=False):
    assert seed in SEEDS and arm in ("W", "R")
    start = perf_counter()
    torch.manual_seed(seed)
    net = Tiny() if smoke else model.ViT()
    init = digest(flat(net.parameters()))
    net.to(device)
    opt = (torch.optim.RAdam(groups(net), lr=.001, betas=(.9, .999), foreach=False,
                             decoupled_weight_decay=True) if arm == "R" else
           torch.optim.AdamW(groups(net), lr=.001, betas=(.9, .999), foreach=False))
    ps = list(net.parameters())

    def batch(idx, gen):
        xy = ((torch.randn(B, 6, generator=gen), torch.randint(10, (B,), generator=gen))
              if smoke else cpu_batch(idx, gen))
        return tuple(t.to(device) for t in xy)

    def reset(state, t):
        restore(net, opt, state)
        for p in ps:
            opt.state[p]["step"].fill_(t)

    def check(t):
        assert all(int(opt.state[p]["step"]) == t for p in ps)

    def evolve(t, xy):
        step(net, opt, xy, rate(t, arm))

    def draw(pick, key):
        assert len(pick) % B == 0 and len(pick.unique()) == len(pick)
        rng = rand(100_000_000+key)
        data = [batch(idx, rng) for idx in pick.split(B)]
        return data, [digest(pick), digest(rng.get_state())]

    gen = rand(10_000+seed)
    order = torch.randperm(N, generator=gen)
    assert len(order.unique()) == N == 45000 and B == 200
    pre, pool_b, pool_s, pool_x, pool_d = order.split((6600, 6000, 20400, 2000, 10000))
    for t, idx in enumerate(pre.split(B), 1):
        evolve(t, batch(idx, gen))
    check(33)
    s33 = snapshot(net, opt)
    out = dict(arm=arm, seed=seed, backend=device, torch=str(torch.__version__), smoke=smoke,
               n=sum(p.numel() for p in ps), init=init, state=tags(s33), order=digest(order),
               pools=[digest(p) for p in (pool_b, pool_s, pool_x, pool_d)])
    print(arm, seed, "prefix", round(perf_counter()-start, 1), flush=True)

    key = 30_000_000 + seed*100
    first, states34, out["first"] = [], [], []
    for b in (0, 1):
        (xy,), marks = draw(indices(pool_b, 1, key+b), key+b)
        first.append(xy)
        out["first"].append(marks)
        reset(s33, 33)
        evolve(34, xy)
        check(34)
        states34.append(snapshot(net, opt))
    out["states"] = [tags(s) for s in states34]

    common_ids, rest = split35(pool_s, key+2)
    assert len(rest) == 20200
    assert torch.cat([common_ids, rest]).unique().numel() == 20400
    out["remaining"] = digest(rest)
    (common,), out["common"] = draw(common_ids, key+2)
    states35 = []
    for s34 in states34:
        reset(s34, 34)
        evolve(35, common)
        check(35)
        states35.append(snapshot(net, opt))
    out["states35"] = [tags(s) for s in states35]
    print(arm, seed, "shared batch", round(perf_counter()-start, 1), flush=True)

    # Separate draws may overlap each other. Neither may reuse an image from 35.
    suffixes, out["suffix"] = [], []
    for k in (key+3, key+4):
        pick = indices(rest, 13, k)
        assert torch.cat([common_ids, pick]).unique().numel() == 14*B
        seq, marks = draw(pick, k)
        suffixes.append(seq)
        out["suffix"].append(marks)
    (readout,), out["read"] = draw(indices(pool_d, 1, key+5), key+5)

    @torch.no_grad()
    def observe():
        x, y = readout
        z = torch.cat([net(chunk) for chunk in x.split(25)]).double()
        assert z.shape == (B, 10)
        return z-z.mean(1, keepdim=True), float(F.cross_entropy(z, y))

    # The readout is fixed across both branches, both suffixes and all steps.
    observations = {}
    for b in (0, 1):
        for t, state in ((34, states34[b]), (35, states35[b])):
            reset(state, t)
            observations[0, t, b] = observe()
    del states34, s34
    for i, seq in enumerate(suffixes, 1):
        for b, state in enumerate(states35):
            reset(state, 35)
            for t, xy in enumerate(seq, 36):
                evolve(t, xy)
                observations[i, t, b] = observe()
            check(48)
        print(arm, seed, "suffix", i, round(perf_counter()-start, 1), flush=True)

    assert len(observations) == 2*len(ROWS) == 56
    u = torch.stack([observations[i, t, 0][0]-observations[i, t, 1][0] for i, t in ROWS])
    assert u.shape == (28, B, 10) and u.sum(2).abs().max() < 1e-10
    matrix = u.flatten(1)
    gram = (matrix @ matrix.T) / (B*10)
    torch.testing.assert_close(gram.diagonal(), u.square().mean((1, 2)), rtol=1e-11, atol=1e-15)
    losses = [[observations[i, t, b][1] for b in (0, 1)] for i, t in ROWS]
    out.update(rows=[list(row) for row in ROWS], gram=gram.tolist(), mean=u.mean(1).tolist(),
               losses=losses, ce=[a-b for a, b in losses])

    if smoke:
        # Replay each whole suffix without restoring 34 or 35. Check both
        # branches at every time, including equality of their common prefixes.
        for i, seq in enumerate(suffixes, 1):
            for b in (0, 1):
                reset(s33, 33)
                for t, xy in enumerate([first[b], common, *seq], 34):
                    evolve(t, xy)
                    ref, ce = observations[0 if t <= 35 else i, t, b]
                    z, value = observe()
                    assert torch.equal(z, ref) and value == ce
                    if t in (34, 35):
                        expected = out["states" if t == 34 else "states35"][b]
                        assert tags(snapshot(net, opt)) == expected
                check(48)
        direct = (u[:, None]*u[None, :]).mean((2, 3))
        torch.testing.assert_close(gram, direct, rtol=1e-11, atol=1e-15)
    reset(s33, 33)
    check(33)
    assert out["state"] == tags(snapshot(net, opt))
    out["total"] = perf_counter()-start
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["W", "R"], required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("."), metavar="DIR")
    args = parser.parse_args()
    path = args.out/f"conditional-{args.arm}-{args.seed}.json"
    if not args.smoke and path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2 if args.smoke else min(4, os.cpu_count() or 2))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model.DEVICE = "cpu"
    batch = None
    if not args.smoke:
        os.environ.setdefault("CIFAR_HOME", "./data")
        if args.device == "cpu":
            CIFAR10(os.environ["CIFAR_HOME"], train=True, download=True)
        batch, _, _ = model.data()
    with sdpa_kernel(SDPBackend.MATH):
        job = run(args.seed, args.arm, args.device, batch, args.smoke)
    data = json.dumps(job, allow_nan=False, separators=(",", ":"))+"\n"
    if not args.smoke:
        args.out.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(data)
    print(args.arm, args.seed, "verified", round(job["total"], 1), flush=True)


if __name__ == "__main__":
    main()
