"""A natural minibatch impulse, independent suffixes and held-out readouts.
Run from repository root using python -B -m phase5.run. No model weights are saved.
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
from phase3.run import Tiny, rate, flat

HORIZONS = (34, 38, 48)
SPLITS = dict(fit=range(7101, 7109), test=range(7201, 7209))


def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def rand(k):
    return torch.Generator().manual_seed(k)


def subset(pool, n, key):
    return pool[torch.randperm(len(pool), generator=rand(key))[:n]]


def run(seed, arm, split, device, cpu_batch, bundle=None, smoke=False):
    assert seed in SPLITS[split] and arm in ("W", "R")
    assert (split == "test") == (bundle is not None)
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

    def reset(s, t):
        restore(net, opt, s)
        for p in ps:
            opt.state[p]["step"].fill_(t)

    def check(t):
        assert all(int(opt.state[p]["step"]) == t for p in ps)

    def evolve(t, xy):
        # Match phase 1, with all 8 microbatches accumulated before an optimizer step.
        step(net, opt, xy, rate(t, arm))

    @torch.no_grad()
    def observe(data):
        z = torch.cat([net(chunk) for x, y in data for chunk in x.split(25)]).double()
        y = torch.cat([y for _, y in data])
        ce = float(F.cross_entropy(z, y))
        prob = z.softmax(-1)
        entropy = float(-(prob * z.log_softmax(-1)).sum(-1).mean())
        brier = float((prob - F.one_hot(y, 10)).square().sum(-1).mean())
        return dict(ce=ce, entropy=entropy, brier=brier), z-z.mean(-1, keepdim=True)

    gen = rand(10_000 + seed)
    order = torch.randperm(N, generator=gen)
    assert len(order.unique()) == N == 45000
    pre, pool_b, pool_s, pool_x, pool_d = order.split((6600, 6000, 20400, 2000, 10000))
    for t, index in enumerate(pre.split(B), 1):
        evolve(t, batch(index, gen))
    check(33)
    s33 = snapshot(net, opt)
    tags = [digest(flat(a)) for a in s33]
    base = flat(ps)
    print(arm, seed, "prefix", round(perf_counter()-start, 1), flush=True)

    out = dict(arm=arm, seed=seed, split=split, backend=device, torch=str(torch.__version__),
               n=base.numel(), init=init, state=tags, order=digest(order),
               pools=[digest(v) for v in (pool_b, pool_s, pool_x, pool_d)],
               groups=[], smoke=smoke)

    def draw(pool, count, key):
        pick = subset(pool, count*B, key)
        assert len(pick.unique()) == count*B
        rng = rand(key+100_000_000)
        xy = [batch(idx, rng) for idx in pick.split(B)]
        return xy, [digest(pick), digest(rng.get_state())]

    # Neither target readout is drawn until the two groups' features are fixed.
    source = 30_000_000 + seed*100
    probe, out["probe"] = draw(pool_x, 3, source+90)
    out["initial_ce"] = observe(probe)[0]["ce"]
    def features(xy):
        reset(s33, 33)
        evolve(34, xy)
        check(34)
        s34 = snapshot(net, opt)
        f, _ = observe(probe)
        f["grad"] = float(flat(p.grad for p in ps).double().norm())
        f["move"] = float((flat(ps).double()-base.double()).norm())
        # Propagate only the explicit decoupled weight decay in a scratch state.
        with torch.no_grad():
            for t in range(35, 49):
                for grp in opt.param_groups:
                    scale = 1-rate(t, arm)*grp['weight_decay']
                    for p in grp["params"]:
                        p.mul_(scale)
        decay_ce = observe(probe)[0]["ce"]
        f["decay"] = decay_ce-f["ce"]
        reset(s34, 34)
        # g=0 is different from grad=None, which would skip the update.
        for p in ps:
            p.grad = torch.zeros_like(p)
        for t in range(35, 49):
            for grp in opt.param_groups:
                grp["lr"] = rate(t, arm)
            opt.step()
        check(48)
        f["free"] = observe(probe)[0]["ce"]-decay_ce
        if smoke:
            for p, m, v in zip(ps, s34[1], s34[2], strict=True):
                torch.testing.assert_close(opt.state[p]["exp_avg"], m*(.9**14), rtol=1e-5, atol=1e-7)
                torch.testing.assert_close(opt.state[p]["exp_avg_sq"], v*(.999**14), rtol=1e-5, atol=1e-8)
        return s34, f

    held = []
    for i in range(2):
        keys = source + 10*i
        a, b, states = [], [], []
        for branch in range(2):
            (xy,), audit = draw(pool_b, 1, keys+branch)
            s34, f = features(xy)
            a.append(audit)
            b.append(f)
            states.append(s34)
        diff = {k: b[0][k]-b[1][k] for k in b[0]}
        pred = None
        if split == "test":
            from .predict import predict
            pred = predict(bundle, arm, seed, dict(diff))
        rec = dict(i=i, first=a, inputs=b, features=diff, pred=pred,
                   states=[[digest(flat(x)) for x in s] for s in states])
        out["groups"].append(rec)
        held.append(states)

    def frozen():
        return hashlib.sha256(json.dumps([[r[k] for k in ("features", "pred", "first", "states")]
                                         for r in out["groups"]], sort_keys=True,
                                        allow_nan=False).encode()).hexdigest()
    out["lock"] = frozen()
    out["locked_seconds"] = perf_counter()-start
    print(arm, seed, "locked", out["lock"][:12], round(out["locked_seconds"], 1), flush=True)
    for rec, states in zip(out["groups"], held, strict=True):
        keys = source + 10*rec["i"]
        suffixes, rec["suffix"] = zip(*(draw(pool_s, 14, keys+k) for k in (2, 3)))
        reads, rec["read"] = zip(*(draw(pool_d, 3, keys+k) for k in (4, 5)))
        ce, dz = {}, {}
        def evaluate(t, i, b):
            for j, data in enumerate(reads):
                f, z = observe(data)
                ce[t, i, j, b] = f["ce"]
                if b == 0:
                    dz[t, i, j] = z
                else:
                    dz[t, i, j] -= z
        for i, suffix in enumerate(suffixes):
            for b, s34 in enumerate(states):
                reset(s34, 34)
                if i == 0:
                    evaluate(34, 0, b)
                for t, xy in enumerate(suffix, 35):
                    evolve(t, xy)
                    if t in HORIZONS:
                        evaluate(t, i, b)
                check(48)
        for j in range(2):
            dz[34, 1, j] = dz[34, 0, j]
            for b in range(2):
                ce[34, 1, j, b] = ce[34, 0, j, b]
        rec.update(delta={}, losses={}, function={})
        for t in HORIZONS:
            name = str(t)
            cells = [[ce[t, i, j, b] for b in range(2)] for i in range(2) for j in range(2)]
            rec["losses"][name] = cells
            rec["delta"][name] = [a-b for a,b in cells]
            # Same image within each inner product for the L2 function target.
            rec["function"][name] = []
            for j in range(2):
                x, y, z = dz[t, 0, j], dz[t, 1, j], dz[34, 0, j]
                rec["function"][name].append([float((u*v).mean()) for u,v in
                                                [(x,x), (y,y), (x,y), (z,x), (z,y)]])
        print(arm, seed, "group", rec["i"], round(perf_counter()-start, 1), flush=True)
    assert frozen() == out["lock"]
    reset(s33, 33)
    check(33)
    assert tags == [digest(flat(x)) for x in snapshot(net,opt)]
    out["total"] = perf_counter()-start
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["W","R"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["cuda","cpu"], default="cpu")
    parser.add_argument("--split", choices=["fit","test"], default="fit")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert (args.arm is None) == (args.seed is None)
    assert (args.split == "test") == (args.model is not None)
    jobs = [(a,s) for s in SPLITS[args.split] for a in "WR"]
    if args.arm:
        assert (args.arm,args.seed) in jobs
        jobs = [(args.arm,args.seed)]
    elif args.smoke:
        jobs = jobs[:2]
    torch.set_num_threads(2 if args.smoke else min(4, os.cpu_count() or 2))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model.DEVICE = "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    bundle = None
    if args.model:
        from .predict import load_model
        bundle = load_model(args.model)
        assert bundle["backend"] == args.device
    batch = None
    if not args.smoke:
        os.environ.setdefault("CIFAR_HOME", "./data")
        if args.device == "cpu":
            CIFAR10(os.environ["CIFAR_HOME"], train=True, download=True)
        batch, _, _ = model.data()
    begin = perf_counter()
    with sdpa_kernel(SDPBackend.MATH):
        for arm, seed in jobs:
            path = args.out/f"memory-{arm}-{seed}.json"
            if not args.smoke and path.exists():
                if not args.resume:
                    raise FileExistsError(path)
                item = json.loads(path.read_text(encoding="utf8"))
                assert [item[k] for k in ("arm","seed","split","backend","smoke")] == [
                    arm,seed,args.split,args.device,False]
                continue
            item = run(seed, arm, args.split, args.device, batch, bundle, args.smoke)
            if args.model:
                item["model_hash"] = hashlib.sha256(args.model.read_bytes()).hexdigest()
            data = json.dumps(item, allow_nan=False, separators=(",",":"))+"\n"
            if not args.smoke:
                with path.open("x", encoding="utf8", newline="\n") as f:
                    f.write(data)
            print(arm, seed, "verified", round(perf_counter()-begin,1), flush=True)


if __name__ == "__main__":
    main()
