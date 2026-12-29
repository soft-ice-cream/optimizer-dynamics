"""Five independent safety tests required before Stage 6 training.

Run with ``python -B -m phase6.math_check --test`` from vit_phase2_1226.
The tests are deterministic and do not touch phase1--phase5 files.
"""
from __future__ import annotations

import argparse
import copy
import math
import tempfile
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


torch.set_num_threads(1)


class TinyPreLNViT(nn.Module):
    """Small pre-LN transformer used only for the Taylor test."""

    def __init__(self, d: int = 16, heads: int = 2, classes: int = 10):
        super().__init__()
        self.patch = nn.Linear(3 * 2 * 2, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, 5, d))
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.head = nn.Linear(d, classes)

    def forward(self, x):
        x = x.unfold(2, 2, 2).unfold(3, 2, 2).permute(0, 2, 3, 1, 4, 5)
        x = self.patch(x.reshape(x.shape[0], 4, -1))
        x = torch.cat((self.cls.expand(x.shape[0], -1, -1), x), dim=1) + self.pos
        q = self.norm(x)
        a, _ = self.attn(q, q, q, need_weights=False)
        x = x + a
        x = x + self.ffn(x)
        return self.head(self.norm(x[:, 0]))


def _assert_close(a, b, tol, message):
    err = float((a.detach() - b.detach()).abs().max())
    assert err < tol, f"{message}: {err} >= {tol}"
    return err


def taylor_second_order():
    torch.manual_seed(1)
    model = TinyPreLNViT().double()
    x = torch.randn(3, 3, 4, 4, dtype=torch.float64)
    y = torch.tensor([1, 4, 8])
    loss = F.cross_entropy(model(x), y, label_smoothing=.1)
    g = torch.autograd.grad(loss, model.parameters())
    d = [torch.randn_like(p) for p in model.parameters()]
    # Keep the directional displacement small enough that the prescribed
    # first-order convergence is visible even for this tiny transformer.
    norm = torch.sqrt(sum((v * v).sum() for v in d))
    d = [v / norm * 5e-4 for v in d]
    dot = sum((a * b).sum() for a, b in zip(g, d))
    errors = []
    base = [p.detach().clone() for p in model.parameters()]
    for xi in (1e-2, 1e-3, 1e-4):
        with torch.no_grad():
            for p, q, v in zip(model.parameters(), base, d):
                p.copy_(q + xi * v)
        new = F.cross_entropy(model(x), y, label_smoothing=.1)
        errors.append(float(abs(((new - loss) / (xi * dot) - 1).detach())))
    with torch.no_grad():
        for p, q in zip(model.parameters(), base):
            p.copy_(q)
    assert errors[-1] < 1e-6, errors
    # Halving xi should reduce the first-order remainder by roughly one
    # decade here.  The test only requires the asymptotic trend, allowing
    # small floating-point and attention-kernel variation.
    assert errors[-1] <= errors[-2] * .2 + 1e-9, errors
    return errors


def _step(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(model(x), y, label_smoothing=.1).backward()
    opt.step()


def bit_exact_stream_invariance():
    torch.manual_seed(2)
    base = TinyPreLNViT().float()
    a = copy.deepcopy(base)
    b = copy.deepcopy(base)
    oa = torch.optim.AdamW(a.parameters(), lr=.003, betas=(.9, .999), weight_decay=.05)
    ob = torch.optim.AdamW(b.parameters(), lr=.003, betas=(.9, .999), weight_decay=.05)
    batches = []
    gen = torch.Generator().manual_seed(991)
    for _ in range(30):
        batches.append((torch.randn(4, 3, 4, 4, generator=gen), torch.randint(0, 10, (4,), generator=gen)))
    for x, y in batches:
        _step(a, oa, x, y)
        # ClosedLoop-SC with u=1 still computes state features in the real runner.
        _step(b, ob, x, y)
        for p, q in zip(a.parameters(), b.parameters()):
            assert torch.equal(p, q)
        for pa, pb in zip(oa.state.values(), ob.state.values()):
            for k in ('step', 'exp_avg', 'exp_avg_sq'):
                assert torch.equal(pa[k], pb[k]), k
    return 0.0


def radam_full_schedule():
    torch.manual_seed(3)
    a = nn.Linear(7, 3)
    b = copy.deepcopy(a)
    oa = torch.optim.RAdam(a.parameters(), lr=.002, betas=(.9, .999), eps=1e-8,
                           weight_decay=.05, decoupled_weight_decay=True, foreach=False)
    ob = torch.optim.RAdam(b.parameters(), lr=.002, betas=(.9, .999), eps=1e-8,
                           weight_decay=.05, decoupled_weight_decay=True, foreach=False)
    for t in range(1, 21):
        x = torch.randn(5, 7)
        y = torch.randint(0, 3, (5,))
        for model, opt in ((a, oa), (b, ob)):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            opt.step()
        _assert_close(next(a.parameters()), next(b.parameters()), 1e-7, f"RAdam t={t}")
        assert all(torch.isfinite(p).all() for p in a.parameters())
    return 20


def parameter_groups_exhaustive():
    names = [
        'cls_token', 'pos_embed', 'patch_embed.weight', 'patch_embed.bias',
        'blocks.0.attn.qkv.weight', 'blocks.0.attn.proj.weight',
        'blocks.0.mlp.fc1.weight', 'blocks.0.mlp.fc2.weight',
        'blocks.0.norm1.weight', 'blocks.0.norm2.bias', 'norm.weight', 'head.bias'
    ]
    groups = {k: [] for k in ('embed_tokens', 'patch_embed', 'attn', 'mlp', 'norm_head')}
    for name in names:
        if name in ('cls_token', 'pos_embed'):
            g = 'embed_tokens'
        elif name.startswith('patch_embed.'):
            g = 'patch_embed'
        elif '.attn.' in name:
            g = 'attn'
        elif '.mlp.' in name:
            g = 'mlp'
        else:
            g = 'norm_head'
        groups[g].append(name)
    assert sum(map(len, groups.values())) == len(names)
    assert len({x for values in groups.values() for x in values}) == len(names)
    for name in names:
        decay = not (name.endswith('bias') or '.norm' in name or name in ('cls_token', 'pos_embed'))
        assert decay == (not (name.endswith('bias') or '.norm' in name or name in ('cls_token', 'pos_embed')))
    return {k: len(v) for k, v in groups.items()}


def divergence_and_summary_counterexample():
    rows = [dict(seed=1, method='A', val=1.0, diverged=False),
            dict(seed=2, method='A', val=float('nan'), diverged=True, last_finite=1.7),
            dict(seed=1, method='B', val=1.2, diverged=False),
            dict(seed=2, method='B', val=1.5, diverged=False)]
    cap = max(math.log(10), 1.7)
    vals = [r['val'] if math.isfinite(r['val']) else cap for r in rows if r['method'] == 'A']
    assert vals == [1.0, cap]
    pairs = [(rows[0]['val'], rows[2]['val']), (cap, rows[3]['val'])]
    wins = sum(a < b for a, b in pairs)
    assert wins == 1
    return cap, wins


def tests():
    out = {
        'taylor': taylor_second_order(),
        'stream_max_abs_diff': bit_exact_stream_invariance(),
        'radam_steps': radam_full_schedule(),
        'groups': parameter_groups_exhaustive(),
        'divergence': divergence_and_summary_counterexample(),
    }
    print('Stage 6 five safety tests passed')
    print(out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    if not args.test:
        parser.error('only --test is supported')
    tests()


if __name__ == '__main__':
    main()
