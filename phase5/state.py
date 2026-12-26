"""Separate paired intervention on parameters and optimizer history.
Each observed parameter state is propagated with each complete pair of moments.
"""
import argparse
import hashlib
import math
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

HORIZONS = (35, 38, 48)


def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def rand(k):
    return torch.Generator().manual_seed(k)


def subset(pool, n, key):
    return pool[torch.randperm(len(pool), generator=rand(key))[:n]]


def multiplier(arm, decay):
    def scale(t):
        a = rate(t,arm)*math.sqrt(1-.999**t)/(1-.9**t)
        if arm=="R":
            inf = 2/(1-.999)-1
            rho = inf-2*t*.999**t/(1-.999**t)
            a *= math.sqrt((rho-4)*(rho-2)*inf/((inf-4)*(inf-2)*rho))
        return a
    k, d = 0., 1.
    for t in range(35,49):
        m = 1-rate(t,arm)*decay
        k = m*k + scale(t)/scale(34)*(.9/math.sqrt(.999))**(t-34)
        d *= m
    return k, d, 1-rate(34,arm)*decay


def run(seed, arm, cpu_batch, smoke=False):
    assert 7301 <= seed <= 7308 and arm in ("W", "R")
    device = "cpu"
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
    print(arm, seed, "prefix", round(perf_counter()-start, 1), flush=True)


    out = dict(arm=arm, seed=seed, backend=device, torch=str(torch.__version__),
               n=sum(p.numel() for p in ps), init=init, state=tags, order=digest(order),
               pools=[digest(v) for v in (pool_b, pool_s, pool_x, pool_d)], smoke=smoke)

    def draw(pool, count, key):
        pick = subset(pool, count*B, key)
        assert len(pick.unique()) == count*B
        rng = rand(key+100_000_000)
        xy = [batch(idx, rng) for idx in pick.split(B)]
        return xy, [digest(pick), digest(rng.get_state())]

    keys = 30_000_000 + seed*100
    probe, out["probe"] = draw(pool_x, 3, keys+90)
    out["first"], states = [], []
    for branch in range(2):
        (xy,), audit = draw(pool_b, 1, keys+branch)
        reset(s33, 33)
        evolve(34, xy)
        check(34)
        out["first"].append(audit)
        states.append(snapshot(net, opt))
    out["states"] = [[digest(flat(x)) for x in s] for s in states]
    # Row index = parameters, column index = two moments taken together.
    grid = [(a,b) for a in range(2) for b in range(2)]
    def set34(a,b):
        mixed = (states[a][0], states[b][1], states[b][2])
        reset(mixed, 34)

    def contrasts(c):
        f00, f01, f10, f11 = c
        p = .5*((f00-f10)+(f01-f11))
        h = .5*((f00-f01)+(f10-f11))
        n = f00-f11
        return n, p, h

    # Define function-valued predictions without using future training batches.
    # Holding every new gradient at zero is only a probe, never a scored training arm.
    free = {}
    observed = {}
    for a,b in grid:
        set34(a,b)
        observed[34,a,b] = observe(probe)
        for param in ps:
            param.grad = torch.zeros_like(param)
        for t in range(35,49):
            for group in opt.param_groups:
                group['lr'] = rate(t,arm)
            opt.step()
            if t in HORIZONS:
                check(t)
                free[t,a,b] = [v.detach().clone() for v in ps]
                observed[t,a,b] = observe(probe)
    assert all(torch.equal(observed[34,a,0][1], observed[34,a,1][1]) for a in range(2))
    out["forecast"] = {str(t): [observed[t,a,b][0]["ce"] for a,b in grid] for t in (34,)+HORIZONS}
    out["free_hash"] = {str(t): [digest(flat(free[t,a,b])) for a,b in grid] for t in HORIZONS}
    # Strong control. Read the previous parameter displacement and the schedule
    # only, with no access to the moment tensors. Use it at 48 only (key -48).
    decay = {id(p): group["weight_decay"] for group in opt.param_groups for p in group["params"]}
    factors = {w: multiplier(arm,w) for w in set(decay.values())}
    out["motion"], out["motion_hash"] = [], []
    for a,b in grid:
        approx = []
        for p,old,x,y in zip(ps,s33[0],states[a][0],states[b][0],strict=True):
            k,d,m = factors[decay[id(p)]]
            # Reproduce decoupled decay rounding at step 34, then extrapolate in FP64.
            v = y.double() - (old*m).double()
            approx.append((x.double()*d+k*v).float())
        free[-48,a,b] = approx
        out["motion_hash"].append(digest(flat(approx)))
        with torch.no_grad():
            for p,v in zip(ps,approx,strict=True):
                p.copy_(v)
        out["motion"].append(observe(probe)[0]["ce"])
    out["locked_seconds"] = perf_counter()-start
    print(arm,seed,"frozen",round(out["locked_seconds"],1),flush=True)
    suffixes, out["suffix"] = zip(*(draw(pool_s, 14, keys+k) for k in (2,3)))
    reads, out["read"] = zip(*(draw(pool_d, 3, keys+k) for k in (4,5)))

    # A prediction is a frozen mapping x -> centered logits. Evaluate both mappings
    # on identical queries without using the true labels to build either predictor.
    frozen = {}
    with torch.no_grad():
        for t in (34,)+HORIZONS+(-48,):
            for a,b in grid:
                if t==34 and b==1:
                    for j in range(2):
                        frozen[t,a,b,j] = frozen[t,a,0,j]
                    continue
                for q,v in zip(ps, states[a][0] if t==34 else free[t,a,b], strict=True):
                    q.copy_(v)
                for j,data in enumerate(reads):
                    frozen[t,a,b,j] = observe(data)[1]
    del free
    trajectories = {}
    for i,suffix in enumerate(suffixes):
        for a,b in grid:
            set34(a,b)
            for t,xy in enumerate(suffix,35):
                evolve(t,xy)
                if t in HORIZONS:
                    for j,data in enumerate(reads):
                        trajectories[t,i,a,b,j] = observe(data)
                if t==35:
                    g = digest(flat(q.grad for q in ps))
                    if b==0:
                        g0 = g
                    else:
                        assert g==g0, "same theta must face the same first gradient"
            check(48)
        print(arm,seed,"suffix",i, round(perf_counter()-start,1),flush=True)
    out["parts"] = {}
    # Each Gram is averaged over all images and all ten centered class scores.
    # Columns: current parameter difference, one-step free history,
    # free parameter, free history, (parameter,history) for suffix 1 and 2,
    # then the two half interaction contrasts.
    for t in HORIZONS:
        cell = dict(ce=[], gram=[])
        for i in range(2):
            for j in range(2):
                cell["ce"].append([trajectories[t,i,a,b,j][0]["ce"] for a,b in grid])
        for j in range(2):
            def pred(k):
                return contrasts([frozen[k,a,b,j] for a,b in grid])
            initial = pred(34)
            assert not initial[2].count_nonzero()
            vec = [initial[1], pred(35)[2], *pred(t)[1:]]
            for i in range(2):
                n,p,h = contrasts([trajectories[t,i,a,b,j][1] for a,b in grid])
                assert (n-p-h).abs().max() < 1.e-11
                vec.extend([p,h])
            for i in range(2):
                aa,ab,ba,bb = [trajectories[t,i,a,b,j][1] for a,b in grid]
                k = .5*((aa-ab)-(ba-bb))
                assert (aa-ab-vec[5+2*i]-k).abs().max() < 1.e-11
                vec.append(k)
            if t==48:
                vec.extend(pred(-48)[1:])  # only the last horizon has the displacement control
            u = torch.stack([a.reshape(-1) for a in vec])
            cell["gram"].append(((u @ u.T)/u.shape[1]).tolist())
        out["parts"][str(t)] = cell
    reset(s33,33)
    assert tags == [digest(flat(x)) for x in snapshot(net,opt)]
    out["total"] = perf_counter()-start
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["W","R"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2 if args.smoke else min(4,os.cpu_count() or 2))
    torch.use_deterministic_algorithms(True)
    model.DEVICE = "cpu"
    batch = None
    if not args.smoke:
        os.environ.setdefault("CIFAR_HOME","./data")
        CIFAR10(os.environ["CIFAR_HOME"],train=True,download=True)
        batch,_,_ = model.data()
    with sdpa_kernel(SDPBackend.MATH):
        rec = run(args.seed,args.arm,batch,args.smoke)
    data = json.dumps(rec, allow_nan=False, separators=(",",":"))+"\n"
    if not args.smoke:
        with Path(f"state-{args.arm}-{args.seed}.json").open("x",encoding="utf8",newline="\n") as f:
            f.write(data)
    print(args.arm,args.seed,"checked",round(rec["total"],1),flush=True)


if __name__ == "__main__":
    main()
