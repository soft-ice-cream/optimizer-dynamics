"""One constrained step, selection on a virtual path, evaluation on a held-out path."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torchvision.datasets import CIFAR10

import train as model
from phase1.run import B, N, groups, lr
from phase1.cpu import restore, snapshot, step
from phase2.gate import grads


def rate(t, arm):
    return lr(t-1, {'W': 'WWW', 'P': 'PPP', 'R': 'radam'}[arm])


def reverse_step(t, arm, wd, m, v, g, adj, external):
    """Transpose update except for H^T @ ug. Both moments are post-step raw tensors."""
    p, u, h = adj
    eta = rate(t, arm)
    c1, c2 = 1-.9**t, 1-.999**t
    scale, eps = eta*math.sqrt(c2)/c1, 1e-8*math.sqrt(c2)
    if arm == 'R':
        inf = 2/(1-.999)-1
        rho = inf-2*t*.999**t/c2
        assert rho > 5
        scale *= math.sqrt((rho-4)*(rho-2)*inf/((inf-4)*(inf-2)*rho))
        eps = 1e-8
    root = v.sqrt()
    den = root+eps
    pa = (scale*p)/den
    um = u-pa
    uv = torch.zeros_like(h) if external else h+torch.where(
        root > 0, .5*pa*m/(root*den), 0.)
    ug = .1*um+.002*g*uv
    return (1-eta*wd)*p, .9*um, .999*uv, ug


def flat(values):
    return torch.cat([a.detach().reshape(-1) for a in values])


def complement(*cols):
    m = torch.stack(cols, 1)
    u, s, _ = torch.linalg.svd(m/m.norm(dim=0).clamp_min(1e-30), full_matrices=False)
    q = u[:, s > 1e-10*s[0]]
    return torch.eye(len(cols[0]), dtype=m.dtype)-q@q.T


def choose(w, a, t, scores):
    perp = complement(a, t)@w
    proj = complement(a, t, w)
    z = {k: -proj@v for k, v in scores.items()}
    norms = {k: float(y.norm()) for k, y in z.items()}
    z = {k: y/norms[k] for k, y in z.items()
         if norms[k] > 1e-12*max(1e-20, float(scores[k].norm()))}
    angle = .1
    while angle >= 1e-7 and perp.norm() > 1e-12*w.norm() and z:
        mid = w+(math.cos(angle)-1)*perp
        delta = {k: math.sin(angle)*perp.norm()*v for k, v in z.items()}
        if all((mid-d.abs()).min() >= 0 for d in delta.values()):
            break
        angle /= 2
    else:
        angle, mid, delta = 0., w, {}
    x = {'base': w}
    for k in scores:
        x[k] = mid+delta[k] if k in delta else w
    for k, neg in [('full', 'minus'), ('pool', 'poolminus')]:
        x[neg] = mid-delta[k] if k in delta else w
    return angle, x, norms


def grad(net, xy):
    net.zero_grad(set_to_none=True)
    for x, y in zip(xy[0].split(25), xy[1].split(25), strict=True):
        (F.cross_entropy(net(x), y)*(len(x)/B)).backward()
    return flat(p.grad for p in net.parameters())


@torch.no_grad()
def evaluate(net, probe):
    loss, correct = [], 0
    for x, y in probe:
        z = torch.cat([net(xi) for xi in x.split(25)]).double()
        loss.append(float(F.cross_entropy(z, y)))
        correct += int((z.argmax(-1) == y).sum())
    return sum(loss)/len(loss), correct/(B*len(loss)), loss


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = torch.nn.Linear(6, 8)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(12)])
        self.head = torch.nn.Linear(8, 10)

    def forward(self, x):
        x = self.patch(x)
        for layer in self.blocks:
            x = x+.2*layer(x).tanh()
        return self.head(x)


def run(seed, arm, smoke=False, time_batches=None, device='cpu', target=None, cpu_batch=None):
    def clock():
        if device == 'cuda':
            torch.cuda.synchronize()
        return perf_counter()
    start = clock()
    torch.manual_seed(seed)
    if smoke:
        def batch(idx, gen):
            return torch.randn(B, 6, generator=gen), torch.randint(10, (B,), generator=gen)
        net = Tiny()
    else:
        os.environ.setdefault('CIFAR_HOME', './data')
        if cpu_batch is None:
            CIFAR10(os.environ['CIFAR_HOME'], train=True, download=True)
            batch, _, _ = model.data()
        else:
            batch = cpu_batch
        net = model.ViT()
    init = hashlib.sha256(flat(net.parameters()).numpy().tobytes()).hexdigest()
    if device == 'cuda':
        # Keep initialization, permutation, crops and flips on the original CPU RNG stream.
        build = batch
        def batch(idx, gen):
            return tuple(v.to(device) for v in build(idx, gen))
        net.to(device)
    opt = (torch.optim.RAdam(groups(net), lr=.001, betas=(.9, .999), foreach=False,
                             decoupled_weight_decay=True) if arm == 'R' else
           torch.optim.AdamW(groups(net), lr=.001, betas=(.9, .999), foreach=False))
    ps = list(net.parameters())
    sizes = [p.numel() for p in ps]
    decay = {id(p): group['weight_decay'] for group in opt.param_groups for p in group['params']}
    wd = flat(torch.full_like(p, decay[id(p)]) for p in ps)
    def unflat(v):
        return [z.view_as(p) for z, p in zip(v.split(sizes), ps, strict=True)]

    @torch.no_grad()
    def write(q):
        for p, z in zip(ps, unflat(q), strict=True):
            p.copy_(z)

    gen = torch.Generator().manual_seed(10000+seed)
    order = torch.randperm(N, generator=gen)
    ids = order.split(B)
    assert len(ids) == 225 and len(order.unique()) == N
    for j in range(32):
        step(net, opt, batch(ids[j], gen), rate(j+1, arm))
    old = flat(ps)
    step(net, opt, batch(ids[32], gen), rate(33, arm))
    s33 = snapshot(net, opt)
    g0 = flat(p.grad for p in ps).double()
    q = flat(ps)
    # Use the same scalar multiplication and rounding as the actual decoupled decay.
    after_decay = flat(x*(1-rate(33, arm)*decay[id(p)]) for x, p in zip(unflat(old), ps, strict=True))
    c = after_decay.double()-old.double()
    d = q.double()-after_decay.double()
    original = q.double()-old.double()
    labels = []
    for name, p in net.named_parameters():
        block = int(name.split('.')[1])+1 if name.startswith('blocks.') else (
            13 if name.startswith(('head.', 'norm.')) else 0)
        labels.append(block)
    assert sorted(labels) == labels and set(labels) == set(range(14))
    lens = [sum(n for j, n in zip(labels, sizes, strict=True) if j == i) for i in range(14)]
    w = torch.stack([y.norm() for y in d.split(lens)])
    assert w.min() > 0, 'zero block, do not silently drop a seed'
    e = torch.cat([y/l for l, y in zip(w, d.split(lens), strict=True)])
    def project(v):
        return torch.stack([u@h for u, h in zip(e.split(lens), v.double().split(lens), strict=True)]).cpu()

    a, tvec = project(g0), project(c)
    print(arm, seed, 'prefix', round(clock()-start, 1), flush=True)
    real = [batch(i, gen) for i in ids[33:48]]
    virtual = [batch(i, gen) for i in ids[48:63]]
    A = [batch(i, gen) for i in ids[63:65]]
    # B is never used until x is locked. Pre-generate once to fix the augmentation stream.
    Bprobe = [batch(i, gen) for i in ids[65:70]]
    out = dict(seed=seed, arm=arm, backend=device, init=init, order=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
               torch=str(torch.__version__), threads=torch.get_num_threads(), n=sum(sizes),
               w=w.tolist(), a=a.tolist(), t=tvec.tolist(), c2=float(c@c), eval={})
    def save():
        if not smoke:
            file = Path(target) if target else Path(f'choose-{arm}-{seed}.json')
            file.write_text(json.dumps(out, allow_nan=False)+'\n', encoding='utf-8', newline='\n')

    def reset33():
        restore(net, opt, s33)
        for p in ps:
            opt.state[p]['step'].fill_(33)

    def advance(stream, record=False):
        tape = []
        for j, xy in enumerate(stream, 34):
            if record:
                before = flat(ps)
            step(net, opt, xy, rate(j, arm))
            if record:
                tape.append((j, before, flat(opt.state[p]['exp_avg'] for p in ps),
                             flat(opt.state[p]['exp_avg_sq'] for p in ps), flat(p.grad for p in ps)))
        assert all(int(opt.state[p]['step']) == 48 for p in ps)
        return tape

    def backward(tape, stream, terminal, external=False):
        adj = terminal, torch.zeros_like(q), torch.zeros_like(q)
        for j, before, m, v, g in reversed(tape):
            write(before)
            qp, up, vp, ug = reverse_step(j, arm, wd, m, v, g, adj, external)
            replay, acts = grads(net, stream[j-34], {'v': unflat(ug)})
            err = float((flat(replay)-g).norm()/g.norm().clamp_min(1e-20))
            out['max_replay'] = max(out.get('max_replay', 0.), err)
            assert err < 1e-4, err
            adj = qp+flat(acts['v']), up, vp
        return project(adj[0])

    time0 = clock()
    tape = advance(virtual, True)
    terminal = sum(grad(net, xy) for xy in A)/len(A)
    end = project(terminal)
    time1 = clock()
    full = backward(tape, virtual, terminal)
    time2 = clock()
    budget = time2-time0
    print(arm, seed, 'virtual+full', round(budget, 1), flush=True)
    external = backward(tape, virtual, terminal, True)
    time3 = clock()
    del tape
    reset33()
    static0 = clock()
    acc = sum(project(grad(net, xy)) for xy in A)
    now, now_s = acc/len(A), clock()-static0
    for xy in virtual:
        acc += project(grad(net, xy))
    n = len(A)+len(virtual)
    pool, pool_s = acc/n, clock()-static0
    elapsed = pool_s
    # Only count completed gradient batches under the measured full decision time.
    for i in ids[70:]:
        if (time_batches is not None and n >= time_batches) or (time_batches is None and elapsed >= budget):
            break
        extra = project(grad(net, batch(i, gen)))
        cost = clock()-static0
        if time_batches is None and cost > budget:
            break
        acc += extra
        n += 1
        elapsed = cost
    scores = dict(full=full, external=external, end=end, now=now, pool=pool, time=acc/n,
                  random=torch.randn(14, generator=torch.Generator().manual_seed(900000+seed), dtype=w.dtype))
    w = w.cpu()
    alpha, x, norms = choose(w, a, tvec, scores)
    out.update(alpha=alpha, b={k: v.tolist() for k, v in scores.items()}, norms=norms,
               x={k: v.tolist() for k, v in x.items()}, time_batches=n,
               seconds=dict(virtual=time1-time0, reverse=time2-time1, full=budget,
                            external_only=time3-time2, now=now_s, pool=pool_s, time=elapsed))
    print(arm, seed, 'locked', n, 'batches, angle', alpha, 'elapsed', round(clock()-start, 1), flush=True)
    save()
    # No decision code below this line. Same nominal step number, moments, LR and real training stream.
    out['cross'] = {k: {} for k in ['VA', 'VB', 'RA', 'RB']}
    for key in ('base', 'full', 'minus', 'now', 'pool', 'time', 'end', 'external', 'random', 'poolminus'):
        reset33()
        offset = e*torch.repeat_interleave(x[key]-w, torch.tensor(lens)).to(device)
        actual = (q.double()+offset).float()
        write(actual)
        shift = actual.double()-q.double()
        move = actual.double()-old.double()
        residual = abs(float(move.norm()/original.norm()-1))
        slope = abs(float((g0@shift)/(g0.norm()*original.norm())))
        assert max(residual, slope) < 1e-4
        ce33, _, _ = evaluate(net, Bprobe)
        trace = advance(real, key == 'base')
        if key == 'base':
            real_tape = trace
            real_terminal = sum(grad(net, xy) for xy in Bprobe)/len(Bprobe)
        ce, accuracy, parts = evaluate(net, Bprobe)
        if key in ('base', 'full', 'minus'):
            out['cross']['RA'][key] = evaluate(net, A)[0]
            out['cross']['RB'][key] = ce
        out['eval'][key] = dict(ce=ce, acc=accuracy, parts=parts, ce33=ce33, norm=residual, slope=slope,
                                dist=float(shift.norm()), offset_err=float((shift-offset).norm()/original.norm()))
        print(arm, seed, key, round(ce, 8), round(clock()-start, 1), flush=True)
        save()
    # Post-hoc exact-path sensitivity diagnoses transfer. Never used to form an intervention.
    out['oracle'] = backward(real_tape, real, real_terminal).tolist()
    save()
    for key in ('base', 'full', 'minus'):
        reset33()
        if key != 'base':
            write((q.double()+e*torch.repeat_interleave(x[key]-w, torch.tensor(lens)).to(device)).float())
        advance(virtual)
        out['cross']['VA'][key] = evaluate(net, A)[0]
        out['cross']['VB'][key] = evaluate(net, Bprobe)[0]
    out['seconds']['total'] = clock()-start
    save()
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['W', 'R', 'P'], default='W')
    parser.add_argument('--seed', type=int, default=6701)
    parser.add_argument('--time-batches', type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.time_batches is not None:
        assert 17 <= args.time_batches <= 172
    torch.set_num_threads(2 if args.smoke else min(4, os.cpu_count() or 2))
    torch.use_deterministic_algorithms(True)
    model.DEVICE = 'cpu'
    with sdpa_kernel(SDPBackend.MATH):
        run(args.seed, args.arm, args.smoke, args.time_batches)
