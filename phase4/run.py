"""Four conditionally independent redraws. Run from the repo root with -m phase4.run."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torchvision.datasets import CIFAR10
import train as model
from phase1.run import B, N, groups
from phase1.cpu import restore, snapshot, step
from phase2.gate import grads
from phase3.run import Tiny, rate, reverse_step, flat, complement, grad, evaluate


def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def circle(a, t, w):
    P = complement(a, t, w)
    wp = complement(a, t)@w
    assert 10.999 < float(P.trace()) < 11.001
    alpha = 0.1
    while alpha >= 1.e-7:
        mid = w+(math.cos(alpha)-1)*wp
        r = math.sin(alpha)*float(wp.norm())
        margin = float((mid-r*P.diag().clamp_min(0.).sqrt()).min())
        if margin >= 0. and r > 1.e-17:
            return P, alpha, mid, r, margin
        alpha *= .5
    raise ArithmeticError("no nondegenerate complete sphere")


def locked(b, samples):
    """May only see the first two draws. Vectors are projected cost gradients."""
    assert len(samples)==2
    s = b/b.norm()
    def mean(k):
        return sum(sample[k] for sample in samples)/2
    delta = mean("q")-mean("e")
    raw = dict(ref=b, pool=mean('h'), all=(b+2*mean('h'))/3,
               end=mean('e'), full=mean('q'), corr=b+delta-s*(s@delta))
    fallback = [name for name, vec in raw.items() if vec.norm()<=1.e-17]
    unit = {name: v/v.norm() if name not in fallback else s for name,v in raw.items()}
    # A sign forecast made before either held-out trajectory exists.
    d1, d2 = [u['q']-u['e'] for u in samples]
    j = (samples[0]['q']@(d2-s*(s@d2))+samples[1]['q']@(d1-s*(s@d1)))/(2*b.norm())
    return unit, fallback, float(j)


def run(seed, arm, smoke=False, device='cpu', target=None, cpu_batch=None, extra=False):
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
    w = w.cpu()
    P, alpha, mid, r, margin = circle(a, tvec, w)
    reserve = ids[33:50]
    pool = order[50*B:]
    assert len(pool)==35000 and len(reserve)==17
    t_static = clock()
    b = P@(sum(project(grad(net, batch(i, gen))) for i in reserve)/len(reserve))
    assert float(b.norm())>1.e-17
    out = dict(arm=arm, seed=seed, backend=device, torch=str(torch.__version__),
               init=init, order=digest(order), state=digest(q), n=sum(sizes),
               w=w.tolist(), a=a.tolist(), t=tvec.tolist(), c2=float(c@c), b=b.tolist(),
               alpha=alpha, r=r, margin=margin, mid=mid.tolist(), draws=[],
               reserve_seconds=clock()-t_static)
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

    def backward(tape, stream, terminal):
        adj = terminal, torch.zeros_like(q), torch.zeros_like(q)
        for j, before, m, v, g in reversed(tape):
            write(before)
            qp, up, vp, ug = reverse_step(j, arm, wd, m, v, g, adj, False)
            replay, acts = grads(net, stream[j-34], {'v': unflat(ug)})
            err = float((flat(replay)-g).norm()/g.norm().clamp_min(1e-20))
            out['max_replay'] = max(out.get('max_replay', 0.), err)
            assert err < 1e-4, err
            adj = qp+flat(acts['v']), up, vp
        return P@project(adj[0])

    # Part of the terminal pullback present even with all gradient feedback removed.
    # Apply the nominal coordinate-wise decoupled decay along the 15 actual rates.
    direct = torch.ones_like(wd,dtype=torch.float64)
    for j in range(34,49):
        direct.mul_(1-rate(j,arm)*wd.double())
    # Only generate held-out orders and crops after the directions are frozen.
    previews, seen, probes = [], [], []
    # Only the separate two-draw supplement enables extra. Its draws have no actions.
    sequence = range(4,6) if extra else range(4)
    for i in sequence:
        if not extra and i==2:
            candidates, fallback, predicted = locked(b, previews)
            xs = {k: mid-r*z for k,z in candidates.items()}
            assert all(float(x.min())>=0 for x in xs.values())
            out.update(unit={k:v.tolist() for k,v in candidates.items()}, fallback=fallback,
                       predicted_J=r*predicted, locked_seconds=clock()-start,
                       lock_order=[d['ids'] for d in out['draws']])
            print(arm, seed, 'locked', round(clock()-start,1),flush=True)
        if not extra and i>=2:
            assert 'unit' in out and len(out['lock_order'])==2
        key = 10*seed+i
        order_gen = torch.Generator().manual_seed(10_000_000+key)
        aug_gen = torch.Generator().manual_seed(20_000_000+key)
        chosen = pool[torch.randperm(len(pool),generator=order_gen)[:17*B]]
        assert len(chosen.unique())==3400
        seen.append(set(chosen.tolist()))
        probes.append(set(chosen[15*B:].tolist()))
        samples = [batch(x,aug_gen) for x in chosen.split(B)]
        stream, probe = samples[:15], samples[15:]
        rec = dict(i=i,ids=digest(chosen), probe_ids=digest(chosen[15*B:]),
                   suffix_ids=digest(chosen[:15*B]), crop_rng=digest(aug_gen.get_state()))
        reset33()
        t0 = clock()
        at = sum(project(grad(net,xy)) for xy in probe)
        ht = sum(project(grad(net,xy)) for xy in stream)
        avec, hvec = P@(at/2), P@((at+ht)/17)
        t1 = clock()
        tape = advance(stream,True)
        terminal = sum(grad(net,xy) for xy in probe)/2
        end = P@project(terminal)
        edecay = P@project(direct*terminal.double())
        t2 = clock()
        base,base_acc,base_parts = evaluate(net,probe)
        t3 = clock()
        full = backward(tape,stream,terminal)
        t4 = clock()
        del tape, terminal
        vec = dict(q=full,e=end,h=hvec,a=avec,edecay=edecay)
        rec.update({k:v.tolist() for k,v in vec.items()})
        rec.update(base=base,static_seconds=t1-t0,end_seconds=t2-t1,
                   back_seconds=t4-t3,full_seconds=t2-t1+t4-t3)
        if i<2:
            previews.append(vec)
        elif not extra:
            losses, accuracy, parts = {'base':base}, {'base':base_acc}, {'base':base_parts}
            errors = {}
            for k,x in xs.items():
                reset33()
                offset = e*torch.repeat_interleave(x-w,torch.tensor(lens)).to(device)
                actual = (q.double()+offset).float()
                write(actual)
                shift = actual.double()-q.double()
                move = actual.double()-old.double()
                norm_err = abs(float(move.norm()/original.norm()-1))
                slope_err = abs(float((g0@shift)/(g0.norm()*original.norm())))
                assert max(norm_err,slope_err)<1e-4
                errors[k] = [norm_err,slope_err,float((shift-offset).norm()/original.norm())]
                advance(stream)
                losses[k],accuracy[k],parts[k] = evaluate(net,probe)
            rec.update(losses=losses,accuracy=accuracy,parts=parts,errors=errors)
        out['draws'].append(rec)
        print(arm,seed,'draw',i+1,round(clock()-start,1),'s',flush=True)
    out['overlap'] = [[len(x&y) for y in seen] for x in seen]
    out['probe_overlap'] = [[len(x&y) for y in probes] for x in probes]
    out['probe_in_preview'] = [len(x & (seen[0]|seen[1])) for x in probes[2:]]
    out['total'] = clock()-start
    assert len(set(d['ids'] for d in out['draws']))==len(sequence)
    assert [d['i'] for d in out['draws']]==list(sequence)
    if extra:
        assert 'unit' not in out and all('losses' not in d for d in out['draws'])
    payload = json.dumps(out,allow_nan=False,separators=(',',':'))+'\n'
    if not smoke:
        with target.open('x',encoding='utf8',newline='\n') as f:
            f.write(payload)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm',choices=['W','R'])
    parser.add_argument('--seed',type=int)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--out',type=Path,default=Path('.'))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--extra',action='store_true',help='Two new derivative measurements only (indices 4,5)')
    args = parser.parse_args()
    if args.extra:
        assert args.arm and args.seed in (6807,6808) and args.device=='cpu'
    assert (args.arm is None)==(args.seed is None)
    jobs=[(arm,seed) for seed in range(6801,6809) for arm in 'WR']
    if args.arm:
        assert (args.arm,args.seed) in jobs
        jobs=[(args.arm,args.seed)]
    elif args.smoke:
        jobs=jobs[:2]
    torch.set_num_threads(2 if args.smoke else min(4, os.cpu_count() or 2))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    model.DEVICE='cpu'
    args.out.mkdir(exist_ok=True,parents=True)
    batch=None
    if not args.smoke:
        os.environ.setdefault('CIFAR_HOME','./data')
        if args.device=='cpu':
            CIFAR10(os.environ['CIFAR_HOME'],train=True,download=True)
        batch,_,_=model.data()
    begin=perf_counter()
    with sdpa_kernel(SDPBackend.MATH):
        for arm,seed in jobs:
            label='extra' if args.extra else 'conditional'
            path=args.out/f'{label}-{arm}-{seed}.json'
            if args.resume and path.exists():
                d=json.loads(path.read_text(encoding='utf8'))
                assert (d['arm'],d['seed'],d['backend'])==(arm,seed,args.device)
                assert [z['i'] for z in d['draws']]==([4,5] if args.extra else [0,1,2,3]) and d['total']>0
                continue
            if not args.smoke and path.exists():
                raise FileExistsError(path)
            x=run(seed,arm,args.smoke,args.device,path,batch,extra=args.extra)
            print('checked',arm,seed,'alpha',x['alpha'],'replay',x['max_replay'],
                  'elapsed',round(perf_counter()-begin,1),flush=True)


if __name__=='__main__':
    main()
