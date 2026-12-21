"""Holdout testing of the pilot label-control experiment. Use PyTorch CPU."""
from label_control import *
from common import table
from scipy.stats import ttest_1samp
from paired_stats import adjust
from calibrated_test import wilson
import sensor_score as ss

M = 1024
RANK = int(.05 * (M + 1))
BLOCK = 4096
REF = ['llr', 'local']


def load_models(name):
    bank = {}
    with np.load(ROOT/f'label_models_{name}.npz', allow_pickle=False) as obj:
        for law in LAWS:
            for key in METHODS:
                for j in range(REPS):
                    base = f'{law}__{j}__{key}'
                    bank[base] = [obj[base + f'__{p}'] for p in range(6)]
    return bank


def pack(bank, limit=12):
    rows = list(bank.values())
    return [[np.stack([w[k] for w in rows[j:j+limit]]) for k in range(6)]
            for j in range(0, len(rows), limit)]


def evaluate(x, groups):
    scores = []
    for A, b, W, d, U, r in groups:
        a = x @ A
        a += b[:, None, :]
        np.tanh(a, out=a)
        h = a @ W
        h += d[:, None, :]
        np.tanh(h, out=h)
        v = (h @ U)[:, :, 0] + r
        scores.append(v.T)
    return np.column_stack(scores)


def generate():
    import sensor_physics as sp
    sp.torch.set_num_threads(1)
    started = time.perf_counter()
    check = 0.
    for i, (name, eps, lam, n) in enumerate(CASES):
        bank = load_models(name)
        keys = REF + list(bank)
        groups = pack(bank)
        assert (M * n) % BLOCK == 0
        data = []
        seeds = []
        example = []
        for split in (0, 1, 2):
            parts = []
            for j in range(M * n // BLOCK):
                seed = 936000000 + i * 1000000 + split * 100000 + j * 100
                seeds.append(seed)
                z = sp.draw(BLOCK, seed, eps, lam, 'cpu', on=(split == 2))['single']
                f = features(z, eps)
                out = evaluate(f, groups)
                if j == 0 and split == 0:
                    direct = np.column_stack([sc.forward(f[:64], w)[0] for w in bank.values()])
                    check = max(check, abs(direct - out[:64]).max())
                    assert check < 2.e-12
                llr, local, _ = ss.projected(ss.components(z, eps), eps, lam)
                scores = np.column_stack([llr, local, (eps * lam**2 / .06) * out])
                assert scores.shape == (BLOCK, len(keys)) and np.isfinite(scores).all()
                if not j:
                    example.append(scores[:128])
                parts.append(scores.reshape(-1, n, len(keys)).sum(1))
                if (j+1) % 8 == 0:
                    print(name, split, j+1, round(time.perf_counter()-started, 1), flush=True)
            data.append(np.concatenate(parts))
            print('evaluated', name, split, round(time.perf_counter()-started, 1), flush=True)
        np.savez_compressed(ROOT/f'label_scores_{name}.npz', keys=keys, scores=np.stack(data),
                            seeds=seeds, example=np.stack(example), n=n, groups=M, k=RANK)
    record('label_eval', dict(max_ensemble_error=check, rank=RANK, groups=M, device='cpu',
                             records=3*M*sum(c[3] for c in CASES), seconds=time.perf_counter()-started))


def paired(case, law, key, other, delta, primary):
    mean, low, high = ci(delta)
    p = ttest_1samp(delta, 0.).pvalue if delta.std() > 1.e-14 else float(abs(mean) < 1.e-14)
    return dict(case=case, law=law, key=key, other=other, delta=mean, low=low, high=high,
                wins=(delta > 0.).sum(), p=p, primary=int(primary), holm='')


def summary():
    all_scores, avg, meta, pairs = [], [], [], []
    for name, eps, lam, n in CASES:
        with np.load(ROOT/f'label_scores_{name}.npz', allow_pickle=False) as d:
            keys = list(d['keys'])
            ref, u, v = d['scores']
            assert int(d['n']) == n and int(d['k']) == RANK
        t = np.sort(ref, axis=0)[-RANK]
        false = u > t
        power = v > t
        for j, key in enumerate(keys):
            f, a, b = wilson(false[:, j])
            p, l, h = wilson(power[:, j])
            all_scores.append(dict(case=name, n=n, key=key, threshold=t[j], k=RANK, groups=M,
                                   false_positive=f, lo0=a, hi0=b, power=p, lo1=l, hi1=h))
            if key in REF:
                meta.append(all_scores[-1])
        powers = {}
        for law in LAWS:
            powers[law] = {}
            for key in METHODS:
                ix = [keys.index(f'{law}__{j}__{key}') for j in range(REPS)]
                p = power[:, ix].mean(0)
                f = false[:, ix].mean(0)
                powers[law][key] = p
                mean, low, high = ci(p)
                avg.append(dict(case=name, n=n, law=law, key=key, power=mean, low=low, high=high,
                                false_positive=f.mean(), sd=p.std(ddof=1), reps=REPS))
            for key, others in [('mix', METHODS[:3] + METHODS[5:]), ('hp', ['hard', 'path', 'mix']),
                                ('path', ['hard', 'measurement'])]:
                for ref_key in others:
                    delta = powers[law][key] - powers[law][ref_key]
                    primary = ((key == 'mix' and ref_key in METHODS[:3]) or
                               (key == 'hp' and ref_key in ['hard', 'path']))
                    pairs.append(paired(name, law, key, ref_key, delta, primary))
        for key in METHODS[:5]:
            diff = powers['triple'][key] - powers['independent'][key]
            pairs.append(paired(name, 'cross', 'triple_' + key, 'independent_' + key, diff, False))
    assert adjust(pairs) == 30
    save('label_results', all_scores)
    save('label_average', avg)
    save('label_references', meta)
    save('label_differences', pairs)
    for r in avg:
        if r['key'] in METHODS[:5]:
            print(r['case'], r['law'], r['key'], round(r['power'], 4), flush=True)


if __name__ == '__main__':
    generate()
    summary()
