"""Paired validation on a fixed CIFAR subset. See pool_resnet_plan.md."""
import pilot as base
from pilot import torch, np, F, OUT, M, N, B
import argparse
import json
import time

K, PAIRS, BETA, DECAY = 16, 16, .9, .99
RATES = (.001, .01)
POOLS = (1, 2, K)
READ = ("uniform", "kay", "single", "last", "ema")


def data_split():
    raw = base.CIFAR10(base.DIR, train=True, download=False)
    with np.load(OUT / "cifar_ids.npz") as orig:
        tr, va = orig["train"], orig["val"]
    assert len(tr) == N and len(va) == 2000 and len(np.unique(np.r_[tr, va])) == N + len(va)
    def images(idx):
        return torch.as_tensor(raw.data[idx], device="cuda").float() / 255
    x = images(tr)
    mu, sd = x.mean((0, 1, 2)), x.std((0, 1, 2))
    def pair(x, idx):
        return ((x-mu)/sd).permute(0, 3, 1, 2), torch.as_tensor(np.asarray(raw.targets)[idx], device="cuda")
    return pair(x, tr), pair(images(va), va)


def batches(key, path):
    rng = np.random.default_rng([388025, key, path])
    epochs = np.stack([rng.permutation(N) for _ in range(K)])
    assert np.array_equal(np.sort(epochs, axis=1), np.tile(np.arange(N), (K, 1)))
    rr = epochs.reshape(-1, B)
    plans = {}
    for p in POOLS:
        ids = np.arange(K*M).reshape(-1, p*M)
        if p > 1:
            ids = rng.permuted(ids, axis=1)
        assert np.array_equal(np.sort(ids, axis=1).ravel(), np.arange(K*M))
        pooled = rr[ids].reshape(K, M, B)
        plans[p] = torch.as_tensor(pooled, device="cuda")
    return plans


def flat(xs):
    return torch.cat([a.detach().reshape(-1) for a in xs]).double()


def load_flat(net, vec):
    with torch.no_grad():
        offset = 0
        for param in net.parameters():
            param.copy_(vec[offset:offset+param.numel()].view_as(param))
            offset += param.numel()
        assert offset == len(vec)


class PoolEngine(base.Engine):
    def step(self):
        # The first call is in the pre-capture warmup. Never rebind these tensors.
        if not hasattr(self, "acc"):
            self.acc = [torch.zeros_like(p, dtype=torch.float64) for p in self.params]
            self.ema = [torch.zeros_like(p) for p in self.params]
        with torch.no_grad():
            torch._foreach_add_(self.acc, self.params)
        super().step()
        with torch.no_grad():
            torch._foreach_lerp_(self.ema, self.params, 1-DECAY)

    @torch.no_grad()
    def begin(self, state):
        self.restore(state)
        torch._foreach_copy_(self.ema, self.params)
        torch._foreach_zero_(self.acc)

    def z(self):
        return flat(self.params) + BETA/(1-BETA)*flat(self.vel)

    def validate(self):
        super().validate()
        self.reset(593)
        self.begin(self.snapshot())
        ids = base.plan(32106, 1, "rr")
        acc = torch.zeros_like(flat(self.params))
        ema = flat(self.params)
        first = ema.clone()
        for idx in ids:
            acc += flat(self.params)
            self.train(idx[None], .001)
            ema = DECAY*ema + (1-DECAY)*flat(self.params)
        e1 = (flat(self.acc)-acc).abs().max().item()
        e2 = (flat(self.ema)-ema).abs().max().item()
        assert e1 < 1e-12 and e2 < 3e-6 and not torch.equal(first, flat(self.params))
        self.checks = dict(pre_sum_max=e1, ema_max=e2)
        print("Readout checks", self.checks, flush=True)

    def prefix(self, seed, lr, common):
        self.begin(common)
        ids = base.plan(7221000+seed, 2, "rr").view(2, M, B)
        zprev = self.z()
        self.train(ids[0], lr)
        z0 = self.z()
        torch._foreach_zero_(self.acc)
        direct = torch.zeros_like(z0)
        for idx in ids[1]:
            self.train(idx[None], lr)
            # Captured backward writes into the static grad buffers every replay.
            direct += flat([p.grad for p in self.params])
        direct /= M
        mean = flat(self.acc) / M
        alpha = lr/(1-BETA)
        end = self.z()
        edge = (z0-end)/(alpha*M)
        scale = (zprev-2*z0+end)/(alpha*M)
        # Independent model for the full gradient: leave graph grad storage intact.
        ref = base.model().cuda().to(memory_format=torch.channels_last)
        load_flat(ref, mean)
        total = torch.zeros_like(mean)
        for x, y in zip(self.x.split(B), self.y.split(B)):
            ref.zero_grad(set_to_none=True)
            F.cross_entropy(ref(x.contiguous(memory_format=torch.channels_last)), y).backward()
            total += flat([p.grad for p in ref.parameters()])
        total /= M
        leak = edge-total
        norm = lambda a: a.norm().item()
        err = norm(direct-edge)
        assert err < 1e-3*max(norm(direct), norm(leak), 1e-7), err
        scale_norm = norm(scale)
        stats = dict(lr=lr, leak=norm(leak), direct_leak=norm(direct-total),
                     edge=norm(edge), gradient=norm(total), scale=scale_norm,
                     ratio=norm(leak)/scale_norm if scale_norm else None, edge_error=err)
        return self.snapshot(), stats

    def branch(self, checkpoint, ids, lr, val):
        self.begin(checkpoint)
        u = torch.zeros_like(flat(self.params))
        w = torch.zeros_like(u)
        for j, steps in enumerate(ids):
            torch._foreach_zero_(self.acc)
            self.train(steps, lr)
            y = flat(self.acc)/M
            u.add_(y, alpha=1/K)
            w.add_(y, alpha=6*(j+1)*(K-j)/(K*(K+1)*(K+2)))
        outputs = []
        for vec in (u, w, y, flat(self.params), flat(self.ema)):
            load_flat(self.net, vec)
            outputs.append(self.scores(val))
        result = np.stack(outputs)
        assert np.isfinite(result).all()
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    key = args.seed
    start = time.perf_counter()
    train, val = data_split()
    eng = PoolEngine(train)
    eng.reset(key)
    eng.train(base.plan(9823000+key, 6, "rr"), .01)
    common = eng.snapshot()
    states, stats = [], []
    for lr in RATES:
        st, record = eng.prefix(key, lr, common)
        states.append(st)
        stats.append(record)
        print("training-only", record, flush=True)
    dest = OUT / ("pool_smoke" if args.smoke else f"pool_val_{key}")
    dest.mkdir(exist_ok=args.smoke)
    pairs = 1 if args.smoke else PAIRS
    ready = time.perf_counter()
    meta = dict(seed=key, pairs=pairs, modes=POOLS, rates=RATES, readouts=READ, K=K,
                beta=BETA, decay=DECAY, device=torch.cuda.get_device_name(), torch=torch.__version__,
                checks=eng.checks, prefix=stats, setup_time=ready-start)
    (dest/"prefix.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    labels = val[1].cpu().numpy()
    for j in range(pairs):
        t = time.perf_counter()
        ids = batches(key, j)
        preds = np.stack([[eng.branch(st, ids[p], lr, val) for p in POOLS]
                          for lr, st in zip(RATES, states)])
        np.savez(dest/f"pair_{j:02d}.npz", logp=preds, labels=labels)
        print(f"pair {j+1}/{pairs} in {time.perf_counter()-t:.2f}s, total {time.perf_counter()-start:.1f}s", flush=True)
    elapsed = time.perf_counter()-ready
    (dest/"run.json").write_text(json.dumps(dict(seconds=elapsed, paths=6*pairs,
                peak_allocated=torch.cuda.max_memory_allocated()), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
