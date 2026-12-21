"""Offline checks for the two learned heads. The bundled inputs are development examples.

python verify_inference.py           # NumPy, SciPy, Numba
python verify_inference.py --torch   # NumPy, SciPy, CPU PyTorch (no Numba required)
python verify_inference.py --make    # rebuild the small fixture after offline.py
"""
import argparse
from data import ROOT, H, N, features, read, np
from policy import (LEVELS, TIMES, WIDE, action, config, decide, decision_features, logits,
                    propose, reconstruct, rollout, scales, weight)

SAMPLE = ROOT / 'controls' / 'inference.npz'
HEADS = ('split273', 'direct273')


def make():
    parts = []
    for domain in (0, 1):
        raw = read('dev' + str(domain))
        off = read('off_dev' + str(domain))
        # Deliberately include large proposals with early and late crossings.
        strong = off['z'][:, :, 3] > .65
        pool = np.flatnonzero(strong.any(1) & (np.arange(len(strong)) >= 16))
        ranked = pool[np.argsort(strong[pool].argmax(1), kind='stable')]
        # Include examples of a less frequent raw amplitude before clipping.
        extra = ([55, 187, 1276, 1703], [1639, 2333, 3515, 4564])[domain]
        ranked = ranked[~np.isin(ranked, extra)]
        ids = np.r_[0:12, extra, ranked[:8], ranked[-8:]]
        item = {k: raw[k][ids] for k in ('a', 'pre', 'pos', 'y')}
        item.update(z=off['z'][ids], v=off['v'][ids], row=ids, domain=np.full(len(ids), domain))
        parts.append(item)
    SAMPLE.parent.mkdir(exist_ok=True)
    np.savez_compressed(SAMPLE, **{k: np.concatenate([d[k] for d in parts]) for k in parts[0]})
    print('development fixture', SAMPLE.name, SAMPLE.stat().st_size, 'bytes')


def check(actual, expected, atol=0.):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
    return float(np.max(np.abs(actual - expected), initial=0))


def check_cost(b, u, y, reference):
    from offline import statistics
    starts = np.tile(np.r_[TIMES, H], (len(y), 1))
    ab = statistics(b, u, y, starts)
    ref_err = check(ab[:, :-1], reference, 2e-6)
    # Exhaust both budgets on separate artificial rows in addition to real proposals.
    ext = np.ones((2, H))
    b = np.vstack([b, 0 * ext[0], 3 * ext[1]])
    u = np.vstack([u, 10 * ext])
    y = np.vstack([y, ext])
    starts = np.tile(np.r_[TIMES, H], (len(y), 1))
    ab = statistics(b, u, y, starts)
    worst = 0.
    for j, start in enumerate(starts.T):
        d = rollout(b, u, start, np.ones(len(y)))
        check(d[np.arange(H)[None, :] < start[:, None]], 0.)
        sq = (d ** 2).mean(1)
        growth = np.maximum(d * (2 * b + d), 0.).mean(1)
        if (sq > .25 + 1e-12).any() or (growth > .4 + 1e-12).any():
            raise AssertionError('energy cap exceeded')
        if j == 0:
            check(sq[-2], .25, 1e-12)
            check(growth[-1], .4, 1e-12)
        check(ab[:, j, 0], sq, 1e-12)
        check(ab[:, j, 1], (d * (y - b)).mean(1), 1e-12)
        for s in LEVELS:
            loss = (((y - b - s*d)**2) - ((y - b)**2)).mean(1)
            worst = max(worst, check(s*(s*ab[:, j, 0]-2*ab[:, j, 1]), loss, 1e-12))
    print('max archived A/B drift', ref_err, 'max action cost error', worst)


def check_prefix(a, h, p, b, u, z):
    for method in HEADS:
        start, amp = action(a, h, p, b, u, method, z)
        if not (np.any(start < H) and np.any(start == H)):
            raise AssertionError('need examples of both decisions')
        d = rollout(b, u, start, amp)
        worst = 0.
        for calibrated in (True, False):
            g = scales()[method]['gamma'] if calibrated else config()[method]['cap']
            full = reconstruct(a, h, p, method, calibrated, details=True)
            check(full['prediction'], b + g*d, 1e-12)
            check(full['start'], np.where(g > 0, start, H))
            check(full['scale'], g*amp, 1e-12)
            for t in range(1, H):
                part = reconstruct(a[:, :N+t], h, p, method, calibrated, details=True)
                fired = full['start'] < t
                check(part['start'], np.where(fired, full['start'], H))
                check(part['scale'], np.where(fired, full['scale'], 0.))
                worst = max(worst, check(part['prediction'], full['prediction'][:, :t], 3e-6))
        print(method, 'starts', (start < H).sum(), '/', len(a), 'max prefix drift', worst)


def check_torch(a, h, p, b, u, z):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    def load(net, arrays, prefix=''):
        net.load_state_dict({k: torch.from_numpy(arrays[prefix+k]) for k in net.state_dict()})
        return net.eval()
    with torch.no_grad():
        gru = load(nn.GRU(24, 64, batch_first=True), weight(WIDE), 'rnn.')
        proj = load(nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)), weight(WIDE), 'head.')
        out, _ = gru(torch.from_numpy(features(a, h, p, b)))
        print('max GRU drift', check(proj(out[:, N:])[:, :, 0].numpy(), u, 5e-6))
        for name in HEADS:
            row = config()[name]
            w = weight(row['model'])
            k = 2 if name == 'split273' else 7
            net = load(nn.Sequential(nn.Linear(24, 32), nn.Tanh(), nn.Linear(32, 16),
                                     nn.Tanh(), nn.Linear(16, k)), w)
            x = (torch.from_numpy(z) - torch.from_numpy(w['mean'])) / torch.from_numpy(w['sd'])
            result = net(x.clamp(-5., 5.))
            err = check(result.numpy(), logits(z, w), 1e-5)
            if k == 2:
                score = result[:, :, 0]
                center = .07 + .93*torch.sigmoid(result[:, :, 1:])
                idx = (center - torch.tensor(LEVELS)).abs().argmin(2)
            else:
                mx, idx = result[:, :, 1:].max(2)
                score = mx - result[:, :, 0]
            start, amp = action(a, h, p, b, u, name, z)
            raw_start, raw_amp = decide(z, w, row['offset'])
            check(raw_start, start)
            for i, values in enumerate(score):
                js = torch.where(values >= row['offset'])[0]
                if len(js):
                    j = js[0].item()
                    check(start[i], TIMES[j])
                    check(raw_amp[i], LEVELS[idx[i, j].item()])
                    check(amp[i], min(LEVELS[idx[i, j].item()], row['cap']) / row['cap'], 1e-12)
                else:
                    check(start[i], H)
                    check(raw_amp[i], 0.)
                    check(amp[i], 0.)
            print(name, 'max logit drift', err, 'hard actions agree')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--torch', action='store_true')
    mode.add_argument('--make', action='store_true')
    args = parser.parse_args()
    if args.make:
        make()
    else:
        with np.load(SAMPLE) as archive:
            a, h, p, y, ref_z, ref_v = (archive[k] for k in ('a', 'pre', 'pos', 'y', 'z', 'v'))
        b, u = propose(a, h, p)
        z = decision_features(a, h, p, b, u)
        print('max archived feature drift', check(z, ref_z, 1e-5))
        if args.torch:
            check_torch(a, h, p, b, u, z)
        else:
            check_cost(b, u, y, ref_v)
            check_prefix(a, h, p, b, u, z)
