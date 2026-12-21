"""Independent recomputation of saved gate predictions and original comparisons.

NumPy only, one CPU thread. No refitting or hyperparameter selection based
on the formal scores. SLSQP's global comparison is checked by a dual gap.
"""
from common import np, ROOT, table, save
from scipy.special import logsumexp
from gateaudit_mix import GROUPS, NS, REF, protect, contrast, adjust

TENSORS = ('slow', 'micro', 'local')
MAIN = ('first', 'poly', 'bias', 'prior', 'global', 'local_plain',
        'local_plain_gaussian', 'local_plain_raw', 'local_full',
        'local_linear', 'local_anti', 'local_full_physical', 'slow_slow')


def check_seeds():
    offsets = [0, *range(10, 26), *range(1010, 1026), 15000,
               15001, 15002, 15101, 15102, 30000, 30001]
    visible = set()
    dev = set()
    for i in range(len(GROUPS)):
        for j in range(20):
            base = 3980000000 + 1000000*i + 40000*j
            for q in offsets:
                assert base + q not in visible
                visible.add(base + q)
        for j in range(2):
            base = 3973000000 + 400000*i + 50000*j
            for q in offsets:
                assert base + q not in dev
                dev.add(base + q)
    assert not visible & dev
    return len(visible), len(dev)


def selected():
    dev = table('gate_dev_grid')
    opts = table('gate_selection')
    result = {}
    for r in opts:
        n = int(r['n'])
        source = r['name'].removesuffix('_physical')
        assert r['based'] == source
        trial = {}
        for row in dev:
            if int(row['n']) != n or row['name'] != source or float(row['coeff']) != 1.:
                continue
            label = int(row['steps']), float(row['reg'])
            trial.setdefault(label, []).append(float(row['gain']))
        assert len(trial) == 9 and all(len(v) == 14 for v in trial.values())
        optimum = max(trial, key=lambda i: np.mean(trial[i]))
        assert optimum == (int(r['steps']), float(r['reg']))
        assert abs(np.mean(trial[optimum]) - float(r['score'])) < 1.e-13
        result[str(n) + '_' + r['name']] = optimum
    assert len(result) == 45
    return result


def project(x, par, raw=False, gaussian=False):
    mask = np.zeros(33) if raw else np.ones(33)
    if raw:
        mask[12:18] = 1.
    assert np.array_equal(par['mask'], mask)
    p = np.log(REF)
    if gaussian:
        p[[2, 3, 4]] = -1000.
    assert np.max(abs(p - par['prior'])) < 1.e-12
    a = np.clip((x - par['mean']) / par['scale'], -5., 5.) * mask
    for i in range(3):
        a = a @ par['W'+str(i)] + par['B'+str(i)]
        if i < 2:
            a = a / (1. + np.exp(-a))
    z = a + p
    return z - logsumexp(z, axis=1, keepdims=True)


def global_gap(S, p):
    # For any feasible p', l(p')-l(p) <= grad(l)(p).(p'-p).
    assert np.min(p) > 0.
    r = np.exp(S - S.max(1, keepdims=True))
    g = (r / (r @ p)[:, None]).mean(0)
    assert abs(g @ p - 1.) < 1.e-12
    return max(0., g.max() - g @ p), max(0., (1.-8.e-9)*g.max() + 1.e-9*g.sum() - g @ p)


def fetch(folder, kind, k, j):
    return np.load(ROOT / ('gateform_' + folder) / f'{kind}_{k}_{j:02d}.npz', allow_pickle=False)


def case(k, j, frozen):
    key = 3980000000 + 1000000*GROUPS.index(k) + 40000*j
    with fetch('models', 'net', k, j) as w, fetch('scores', 'score', k, j) as s, \
         fetch('cache', 'train', k, j) as a, fetch('data', 'test', k, j) as b:
        assert all(int(f['seed']) == key for f in (s, a, b)) and int(w['s']) == key
        names = list(s['keys'])
        assert len(names) == len(set(names)) == 61
        y = b['Y']
        assert np.array_equal(b['peak'], s['peak'])
        data = {tag: b['b__'+tag] for tag in ('X', 'Xphysical', *TENSORS)}
        hi = {tag: b['b__fine_'+tag] for tag in TENSORS}
        tx = {v: a['a__'+v] for v in ('X', 'Xphysical')}
        seen = {}
        gap = []
        for z in TENSORS:
            scores = a['a__'+z]
            assert scores.shape == (8192, 13, 8) and np.isfinite(scores).all()
            assert np.max(abs(scores[:, :, 1])) == 0.
            if z == 'local':
                training = scores[:, 0].copy()
            for n in NS:
                p = w['weights_'+str(n)+'_'+z]
                assert abs(p.sum()-1.) < 1.e-12
                uncon, bound = global_gap(scores[:n, 0], p)
                gap.append(dict(group=k, repeat=j, n=n, tensor=z, minimum=p.min(),
                                mass=abs(p.sum()-1.), unconstrained=uncon, gap=bound))
                name = str(n) + '_global' + ('' if z == 'local' else '_'+z)
                seen[name] = z, np.log(p)
        seen['prior'] = 'local', np.log(REF)
        maximum = maskerr = prep = distinct = 0.
        for name, (steps, reg) in frozen.items():
            n, z, noise, *suffix = name.split('_')
            n = int(n)
            par = {q.split('__')[-1]: w[q] for q in w.files if q.startswith(name+'__')}
            assert (int(par['steps']), float(par['reg'])) == (steps, reg)
            assert int(par['seed']) == key+30000 and int(par['n']) == n
            assert str(par['key']) == noise and str(par['tensor']) == z
            assert all(bool(par[k0]) == (k0 in suffix) for k0 in ('physical','raw','gaussian'))
            assert float(par['coeff']) == 1.
            tag = 'Xphysical' if 'physical' in suffix else 'X'
            u = tx[tag][:n]
            mean = u.mean(0)
            std = np.maximum(np.sqrt(np.mean((u-mean)**2, axis=0)), .0001)
            prep = max(prep, np.max(abs(mean - par['mean'])), np.max(abs(std - par['scale'])))
            assert prep < 1.e-12
            ll = project(data[tag], par, 'raw' in suffix, 'gaussian' in suffix)
            maximum = max(maximum, abs(np.exp(ll).sum(axis=1)-1.).max())
            if 'gaussian' in suffix:
                high = ll.copy()
                high[:, [2, 3, 4]] = -np.inf
                high -= logsumexp(high, axis=1, keepdims=True)
                for block in (data, hi):
                    maskerr = max(maskerr, np.max(abs(
                        logsumexp(block[z]+ll, axis=1) - logsumexp(block[z]+high, axis=1))))
                trainlog = project(u, par, False, True)
                no = trainlog.copy()
                no[:, [2, 3, 4]] = -np.inf
                no -= logsumexp(no, axis=1, keepdims=True)
                maskerr = max(maskerr, np.max(abs(logsumexp(training[:n]+trainlog, axis=1)
                                                  - logsumexp(training[:n]+no, axis=1))))
            if name.endswith('_local_slow'):
                ids = np.random.default_rng(key + 30001).integers(n, size=(steps, 256))
                distinct = max(distinct, abs(len(np.unique(ids))-int(par['distinct'])))
            seen[name] = z, ll
        fixed = {'first': 0, 'second': 1, 'odd': 2, 'poly': 3, 'bias': 7, 'student': 6}
        assert set(seen) | set(fixed) == set(names)
        def score(v, name):
            if name in fixed:
                return v['local'][:, fixed[name]]
            tag, logp = seen[name]
            return logsumexp(logp + v[tag], axis=1)
        raw = np.column_stack([score(data, name) for name in names])
        model = protect(raw, y)
        fine = protect(np.column_stack([score(hi, name) for name in names]), y)
        diff = np.max(abs(model-s['ll']))
        rawdiff = np.max(abs(raw-s['raw']))
        finediff = np.max(abs(fine-s['fine']))
        assert max(diff, rawdiff, finediff, maximum, distinct, maskerr) < 1.e-9
        rec = dict(group=k, repeat=j, seed=key, raw=rawdiff, ll=diff, fine=finediff,
                   mass=maximum, preprocessing=prep, mask_difference=maskerr,
                   minibatch_count=distinct, max_global_gap=max(r['gap'] for r in gap))
        return rec, gap, {name: np.array([model[:, i].mean(), fine[:, i].mean(), raw[:, i].mean()])
                          for i, name in enumerate(names)}


def stats(allrows, group):
    result = []
    for k in (list(GROUPS) if group else ['all']):
        for n in NS:
            main = str(n) + '_local_slow'
            def v(name):
                return np.asarray([np.mean([allrows[z, j][name]
                  for z in (GROUPS if k == 'all' else k)], axis=0) for j in range(20)])
            for a in MAIN:
                key = a if a in ('first','poly','bias','prior') else str(n)+'_'+a
                delta = v(main) - v(key)
                result.append(dict(group=k, n=n, first=main, second=key,
                                    **contrast(delta[:, 0]), fine=delta[:, 1].mean(),
                                    raw=delta[:, 2].mean()))
    adjust(result)
    prior = table('gateform_' + ('group' if group else 'primary'))
    z = {(r['group'], int(r['n']), r['second']): r for r in prior}
    assert len(result) == len(z) == len(prior)
    for r in result:
        a = z[r['group'], r['n'], r['second']]
        assert int(a['both']) == r['result'] and a['first'] == r['first']
        err = max(abs(r[tag]-float(a[tag])) for tag in
                  ('delta','lo','hi','wins','losses','p','sign','fine','raw'))
        r['max_difference'] = max(err, abs(r['p_holm']-float(a['holm'])),
                                  abs(r['sign_holm']-float(a['holm_sign'])))
        assert r['max_difference'] < 1.e-9
    return result


def main():
    formal, dev = check_seeds()
    locked = selected()
    print('distinct main and dev seeds', formal, dev, 'configurations', len(locked), flush=True)
    records, gaps, observed = [], [], {}
    for k in GROUPS:
        for j in range(20):
            r, g, pred = case(k, j, locked)
            records.append(r)
            gaps.extend(g)
            observed[k, j] = pred
        print(k, 'max gap', max(r['gap'] for r in gaps), flush=True)
    save('gateaudit_scores', records)
    save('gateaudit_global', gaps)
    tests = stats(observed, False) + stats(observed, True)
    save('gateaudit_statistics', tests)
    print('max statistics difference', max(r['max_difference'] for r in tests))


if __name__ == '__main__':
    main()
