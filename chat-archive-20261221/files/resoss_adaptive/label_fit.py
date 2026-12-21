"""Pilot and training loops for a budgeted comparison of label methods."""
from label_control import *
import sensor_score as ss


def budget(law, method):
    extra = law == 'independent' and method in ('measurement', 'measurement_equal', 'mix')
    factor = 3 if extra else 1
    pilot = PILOT if method in ('mix', 'hp') else 0
    used = (BUDGET - pilot) // factor
    if method.endswith('_equal'):
        used = (BUDGET - PILOT) // (3 if law == 'independent' else 1)
    return used, pilot // factor, used * factor + pilot


def fit_one(idx, law, j, probe):
    name, eps, lam, n = CASES[idx]
    c = eps * lam**2 / .06
    common = 931000000 + idx*1000000 + j*50000
    seed = common + LAWS.index(law)*20000
    start = time.perf_counter()
    # The methods are nested prefixes of the same simulation, never used for
    # coefficient fitting. Costs below are per independently deployed method.
    X = sample(seed, eps, lam, law, BUDGET)
    t = time.perf_counter()
    P = sample(seed+10000, eps, lam, law, PILOT)
    w = init(common+45000, X[0].shape[-1])
    d = len(X[2])
    pm = budget(law, 'mix')[1] // d
    short = P[0][:pm], P[1][:pm], P[2]
    p_cov = covariance(short, w, c)
    h_cov = covariance(P, w, c) if law == 'independent' else p_cov
    alpha = [*UNITS, minimum(p_cov), pair_coeff(h_cov), *UNITS]
    pilot_elapsed = time.perf_counter() - t
    bank = {}
    label_rows, gradient_rows = [], []
    for method, a in zip(METHODS, alpha):
        used, pilot, total = budget(law, method)
        assert used % d == pilot % d == 0
        assert total <= BUDGET
        if method in ('mix', 'hp'):
            assert pilot > 0
        if not method.endswith('_equal'):
            assert total == BUDGET
        t0 = time.perf_counter()
        z = train(X, a, used // d, w, common+46000, c)
        elapsed = time.perf_counter() - t0
        assert all(np.isfinite(v).all() for v in z)
        bank[method] = z
        label_rows.append(dict(case=name, law=law, rep=j, seed=seed, pilot_seed=seed+10000 if pilot else '',
            key=method, inputs=used, pilot_inputs=pilot, paths=total, groups=used // d,
            hard=a[0], measurement=a[1], path=a[2], elapsed=elapsed, shared_max_data=t-start,
            shared_pilot=pilot_elapsed, steps=STEPS, rows=ROWS))
    matrices = dict(pilot=p_cov, pilot_hp=h_cov)
    for point, theta in (('init', w), ('trained', bank['hard'])):
        C = covariance(probe, theta, c)
        matrices[point] = C
        # Each covariance is estimated on the same independent probe for all methods.
        for method, a in zip(METHODS, alpha):
            used, pilot, total = budget(law, method)
            var = float(a @ C @ a)
            assert var >= 0.
            gradient_rows.append(dict(case=name, law=law, rep=j, point=point, key=method,
                probe=len(probe[0]), trace=var, cost_adjusted=var/(used//d),
                batch_variance=var/(ROWS//d), unscaled=var*c**4))
    return bank, label_rows, gradient_rows, matrices


def run():
    results = []
    variance = []
    start = time.perf_counter()
    for idx, (name, eps, lam, _) in enumerate(CASES):
        cache, matrices = {}, {}
        for h, law in enumerate(LAWS):
            seed = 934000000 + 200000*idx + 10000*h
            probe = sample(seed, eps, lam, law, 2048*len(WEIGHTS[law]))
            for j in range(REPS):
                bank, rows, cov, M = fit_one(idx, law, j, probe)
                results.extend(rows)
                variance.extend(cov)
                for method, pars in bank.items():
                    for l, val in enumerate(pars):
                        cache[f'{law}__{j}__{method}__{l}'] = val
                for point, C in M.items():
                    matrices[f'{law}__{j}__{point}'] = C
                print('fit', name, law, j, round(time.perf_counter()-start, 2), flush=True)
        np.savez_compressed(ROOT/f'label_models_{name}.npz', **cache)
        np.savez_compressed(ROOT/f'label_cov_{name}.npz', **matrices)
    save('label_training', results)
    save('label_variance', variance)
    record('label_fit', dict(models=len(results), reps=REPS, steps=STEPS, rows=ROWS,
                            seconds=time.perf_counter()-start))
    print('frozen', len(results), flush=True)


def timing():
    """Wall time per approach for a standalone draw. Timings exclude physical testing."""
    data = []
    for i, (name, eps, lam, _) in enumerate(CASES):
        for h, law in enumerate(LAWS):
            for j in range(3):
                base = 935000000 + 200000*i + h*90000 + j*25000
                g = np.random.default_rng(base + 19000)
                for key in g.permutation(METHODS[:5]):
                    used, pilot, paths = budget(law, key)
                    start = time.perf_counter()
                    if not pilot:
                        a = UNITS[METHODS.index(key)]
                    else:
                        block = sample(base+10000, eps, lam, law, pilot, key == 'mix')
                        initw = init(base+18000, block[0].shape[-1])
                        if key == 'hp':
                            # The unused measurement column was not generated.
                            block[1][:, :, 1] = 0.
                        V = covariance(block, initw, eps*lam**2/.06)
                        a = minimum(V) if key == 'mix' else pair_coeff(V)
                    t1 = time.perf_counter()
                    if key == 'hard':
                        raw = ss.generate(base, eps, lam, law, total=used)
                        dim = raw.shape[:2]
                        x = features((raw @ sa.BASIS).reshape(-1,12,2), eps).reshape(*dim, -1)
                        y = np.zeros((*dim,3))
                        y[:, :-1, 0] = 1.
                        batch = (x, y, WEIGHTS[law])
                    else:
                        batch = sample(base, eps, lam, law, used, key in ('measurement', 'mix'))
                    t2 = time.perf_counter()
                    w = init(base+18000, batch[0].shape[-1])
                    fit = train(batch, a, len(batch[0]), w, base+18500, eps*lam**2/.06)
                    assert all(np.isfinite(u).all() for u in fit)
                    t3 = time.perf_counter()
                    data.append(dict(case=name, law=law, key=key, rep=j, paths=paths, inputs=used,
                        pilot=t1-start, simulation=t2-t1, optimization=t3-t2, total=t3-start))
        print('timing', name, flush=True)
    save('label_timing', data)


if __name__ == '__main__':
    run()
    timing()
