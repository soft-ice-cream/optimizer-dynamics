"""Study 2 deployment checks on the bundled first-study development fixture.

python verify_vpolicy.py           # every start/gain/scale and all prefixes of v273
python verify_vpolicy.py --all     # also all prefixes of the other frozen methods
python verify_vpolicy.py --torch   # CPU PyTorch export check, no Numba needed
"""
import argparse
from verify_inference import SAMPLE, check
from vpolicy import (GAINS, H, MAXIMUM, N, SCALES, TIMES, choose_v, decision_features,
                     logits, np, propose, rollout, update, va, vcfg, vscales, weight)


def costs(b, u, y, reference):
    from voffline import statistics
    indices = np.tile(np.r_[TIMES, H], (len(y), 1))
    grid = np.stack([statistics(b, u*k, y, indices) for k in GAINS], axis=2)
    check(grid[:, :-1, 1], reference, 2e-6)
    # In particular k is applied BEFORE the causal energy bounds. The scale
    # applies AFTER the bounds and multiplies A quadratically and B linearly.
    worst = 0.
    for j, t in enumerate(indices.T):
        for i, k in enumerate(GAINS):
            d = rollout(b, k*u, t, np.ones(len(t)))
            check(d[np.arange(H)[None, :] < t[:, None]], 0.)
            if np.max((d*d).mean(1)) > .25+1e-12:
                raise AssertionError('correction energy exceeded')
            if np.max(np.maximum(0., d*(2*b+d)).mean(1)) > .40+1e-12:
                raise AssertionError('energy growth exceeded')
            a, v = grid[:, j, i].T
            check(a, (d*d).mean(1), 1e-12)
            check(v, (d*(y-b)).mean(1), 1e-12)
            for s in SCALES:
                change = (((y-b-s*d)**2) - ((y-b)**2)).mean(1)
                worst = max(worst, check(change, s*(s*a-2*v), 1e-12))
    print('max study 2 action cost error', worst)


def verify(a, h, p, b, u, z, all_methods):
    for name, cfg in vcfg().items():
        t, s, k = va(a, h, p, b, u, name, z)
        d = rollout(b, u*k[:, None], t, s)
        worst = 0.
        for calibrated in (False, True):
            g = vscales()[name]['gamma'] if calibrated else cfg['cap']
            full = update(a, h, p, name, calibrated, details=True)
            check(full['baseline'], b, 1e-12)
            check(full['prediction'], b+g*d, 1e-12)
            check(full['start'], np.where(g > 0, t, H))
            check(full['scale'], np.where(t < H, g*s, 0.))
            if name != 'v273' and not all_methods:
                continue
            for j in range(1, H):
                short = update(a[:, :N+j], h, p, name, calibrated, details=True)
                fired = full['start'] < j
                check(short['start'], np.where(fired, full['start'], H))
                check(short['scale'], np.where(fired, full['scale'], 0.))
                # Only gain values attached to executed decisions are meaningful.
                check(short['gain'][fired], k[fired])
                check(short['baseline'], b[:, :j], 1.e-11)
                worst = max(worst, check(short['prediction'], full['prediction'][:, :j], 3e-6))
        if name == 'v273' or all_methods:
            fired = full['start'] < H
            check(full['gain'][fired], k[fired])
            print(name, 'calibrated starts', fired.sum(), '/', len(a), 'max prefix drift', worst)
    print('all frozen methods agree with full-length rollout')


def torch_export(z):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    with torch.no_grad():
        inputs = torch.from_numpy(z)
        prior = 4.*(inputs[:, :, 23]-np.log(11.))
        for name, cfg in vcfg().items():
            if cfg.get('model') != name:
                continue
            w = weight(name)
            net = nn.Sequential(nn.Linear(24, 32), nn.Tanh(), nn.Linear(32, 16),
                                nn.Tanh(), nn.Linear(16, 10))
            net.load_state_dict({key: torch.from_numpy(w[key]) for key in net.state_dict()})
            x = (inputs - torch.from_numpy(w['mean'])) / torch.from_numpy(w['sd'])
            y = net.eval()(x.clamp(-5., 5.))
            err = check(y.numpy(), logits(z, w), 1e-5)
            margin = y[:, :, 0] + prior
            kg = torch.softmax(y[:, :, 1:6]*1.6, dim=-1).argmax(2)
            sg = torch.softmax(y[:, :, 6:]*1.6, dim=-1).argmax(2)
            start, scale, gain = choose_v(z, w, cfg['offset'])
            for i, row in enumerate(margin):
                js = torch.where(row >= cfg['offset'])[0]
                if len(js):
                    j = js[0].item()
                    check(start[i], TIMES[j])
                    check(gain[i], GAINS[kg[i, j].item()])
                    check(scale[i], SCALES[sg[i, j].item()]/MAXIMUM)
                else:
                    check(start[i], H)
                    check(scale[i], 0.)
            print(name, 'max logit drift', err, 'hard actions agree')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--torch', action='store_true')
    mode.add_argument('--all', action='store_true')
    args = parser.parse_args()
    with np.load(SAMPLE) as f:
        a, h, p, y, ref_z, ref_v = (f[key] for key in ('a', 'pre', 'pos', 'y', 'z', 'v'))
    b, u = propose(a, h, p)
    z = decision_features(a, h, p, b, u)
    check(z, ref_z, 1.e-5)
    if args.torch:
        torch_export(z)
    else:
        costs(b, u, y, ref_v)
        verify(a, h, p, b, u, z, args.all)
