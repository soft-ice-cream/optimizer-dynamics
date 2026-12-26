"""One-shot ViT direction check. No persistent parameter updates beyond the paired prefix."""
import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp
from torch.nn.attention import SDPBackend, sdpa_kernel
from torchvision.datasets import CIFAR10

import train as model
from phase1.cpu import restore, snapshot, step
from phase1.run import B, N, groups, lr

SEEDS = (6401, 6402, 6403)
K = 8


def dot(x, y):
    return sum((u.double() * v.double()).sum().item() for u, v in zip(x, y, strict=True))


def prefix(seed, batch):
    states = {}
    for name in 'WP':
        torch.manual_seed(seed)
        net = model.ViT()
        opt = torch.optim.AdamW(groups(net), lr=.001, betas=(.9, .999), foreach=False)
        gen = torch.Generator().manual_seed(10000 + seed)
        order = torch.randperm(N, generator=gen)
        for i, ix in enumerate(order[:32 * B].split(B)):
            step(net, opt, batch(ix, gen), lr(i, name * 3))
        states[name] = snapshot(net, opt)
        print('prefix', seed, name, flush=True)
    gen = torch.Generator().manual_seed(900000 + seed)
    # Probe A and probe B are held out from both prefixes and all sampled updates.
    probe = order[32 * B:33 * B]
    pool = order[33 * B:]
    assert len(pool) == 38400 and len(probe) == 200
    data = batch(probe, gen)
    draws = [batch(pool[torch.randperm(len(pool), generator=gen)[:B]], gen) for _ in range(K)]
    rays, radii = {}, {}
    for d in 'WP':
        updates = []
        for xy in draws:
            restore(net, opt, states[d])
            step(net, opt, xy, lr(32, 'WWW'))
            assert opt.state[next(iter(net.parameters()))]['step'].item() == 33
            updates.append(tuple(p.detach() - w for p, w in zip(net.parameters(), states[d][0], strict=True)))
        avg = [torch.stack(block).double().mean(0).float() for block in zip(*updates, strict=True)]
        norms = []
        for update in updates:
            for t, mu in zip(update, avg, strict=True):
                t.sub_(mu)
            length = math.sqrt(dot(update, update))
            assert length > 1e-12
            norms.append(length)
            for t in update:
                t.div_(length)
        radii[d] = math.sqrt(sum(t*t for t in norms) / K)
        rays[d] = updates
    net.eval()
    return net, {k: tuple(v[0]) for k, v in states.items()}, rays, data, radii


@torch.no_grad()
def response(net, base, delta, x):
    names = tuple(dict(net.named_parameters()))
    plus = tuple(w + u for w, u in zip(base, delta, strict=True))
    minus = tuple(w - u for w, u in zip(base, delta, strict=True))
    chunks = []
    with sdpa_kernel(SDPBackend.MATH):
        for xx in x.split(25):
            def read(ws):
                out = functional_call(net, dict(zip(names, ws, strict=True)), (xx,), strict=True)
                return out - out.mean(1, keepdim=True)
            z, dz = jvp(read, (base,), (delta,))
            chunks.append((z, dz, read(plus), read(minus)))
    return [torch.cat(v).double() for v in zip(*chunks, strict=True)]


def ce(z, y):
    return F.cross_entropy(z, y)


def statistics(z, t, p, m, y):
    # t = h J v. All CE terms use raw class-centered logits.
    def slope(idx):
        grad = z[idx].softmax(-1) - F.one_hot(y[idx], z.shape[1])
        return (grad * t[idx]).sum(-1).mean().item()
    a, b = slice(0, len(y)//2), slice(len(y)//2, None)
    A, Bval = slope(a), slope(b)
    baseline = ce(z[b], y[b]).item()
    loss_p, loss_m = [ce(q[b], y[b]).item() - baseline for q in (p, m)]
    coin = (loss_p + loss_m)/2
    selected = loss_m if A > 0 else loss_p if A < 0 else coin
    odd, even = (p - m)/2, (p + m)/2 - z
    grad = z[b].softmax(-1) - F.one_hot(y[b], z.shape[1])
    drift = (grad * even[b]).sum(-1).mean().item()
    kl = sum((z[b].softmax(-1)*(z[b].log_softmax(-1)-q[b].log_softmax(-1))).sum(-1).mean().item()/2
             for q in (p, m))
    assert abs(coin-drift-kl)<2e-12 and kl >= -1e-13
    return dict(slope_A=A, slope_B=Bval, positive=loss_p, negative=loss_m,
                random=coin, selected=selected, oracle=min(loss_m,loss_p),
                drift=drift, kl=kl), odd, even


def projected(v):
    return v-v.mean(1,keepdim=True)


def run(seed):
    os.environ.setdefault('CIFAR_HOME', './data')
    CIFAR10(os.environ['CIFAR_HOME'],train=True,download=True)
    model.DEVICE = 'cpu'
    batch, _, _ = model.data()
    net, weights, rays, (x,y), radius = prefix(seed,batch)
    h = math.sqrt(radius['W'] * radius['P'])
    result = dict(seed=seed, radii=radius, h=h, cells={}, gram={})
    for r in 'WP':
        all_rays = []
        for d in 'WP':
            details, ts, odds, evens = [], [], [], []
            for v in rays[d]:
                assert abs(dot(v, v)-1) < 5e-6
                impulse = tuple(h*t for t in v)
                z,t,p,m = response(net, weights[r], impulse, x)
                row, odd, even = statistics(z,t,p,m,y)
                details.append(row)
                ts.append(t)
                odds.append(odd)
                evens.append(even)
            t,o,e = [projected(torch.stack(l)) for l in (ts,odds,evens)]
            all_rays.append(t.flatten(1)/h)
            # Empirical variance across 2K equiprobable signed perturbations.
            q = torch.cat([e+o,e-o])
            var = q.var(dim=0,correction=0).mean()
            assert torch.allclose(var,o.square().mean()+e.var(dim=0,correction=0).mean(),atol=1e-14,rtol=1e-11)
            val = dict(T=t.square().mean().item()/h**2,
                       finite=var.item()/h**2,
                       odd_error=((o-t).norm()/t.norm()).item(),
                       even_ratio=(e.norm()/t.norm()).item(), rows=details)
            result['cells'][r+d] = val
            print('cell',r+d,val['T'],val['finite'],val['odd_error'],flush=True)
        U = torch.cat(all_rays)
        result['gram'][r]=((U@U.T)/U.shape[1]).tolist()
    return result


def smoke():
    # Synthetic local check of AD, likelihood identity and parameter packing.
    torch.manual_seed(71)
    net=model.ViT().eval()
    base=tuple(p.detach() for p in net.parameters())
    delta=tuple(torch.randn_like(p)*1e-5 for p in base)
    inputs=torch.randn(8,3,32,32)
    z,t,p,m=response(net,base,delta,inputs)
    row,o,e=statistics(z,t,p,m,torch.arange(8))
    err=((o-t).norm()/t.norm()).item()
    print('AD check',err,'CE identity residual',abs(row['random']-row['kl']-row['drift']))
    assert err<.03


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,choices=SEEDS)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(min(os.cpu_count() or 2,4))
    torch.use_deterministic_algorithms(True)
    if args.smoke:
        smoke()
    else:
        assert args.seed in SEEDS
        record=run(args.seed)
        Path(f'rays-{args.seed}.json').write_text(json.dumps(record,allow_nan=False)+'\n',encoding='utf8')
