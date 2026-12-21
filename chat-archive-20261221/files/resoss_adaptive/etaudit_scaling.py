"""Controlled mismatch in the affine surrogate. No neural-network test data.

Run from resoss_adaptive, either 'python -B -u etaudit_scaling.py finite'
or 'python -B -u etaudit_scaling.py scaling'. Outputs contain every block
configuration and both initial controls. Jdiff is computed as a sum of
squares of the control deviation, avoiding subtraction of nearly equal risks.
"""
from common import np, save, time, sys
from etaudit_affine import (
    AMP, build, draws, optimal, parameters, real, finite_control, green_control,
    local_model, condense, cmplx, objective)
from ends_transport import prep, initial

SEED = 2955000000


def evaluate(pars, law, x0, cap, methods):
    m, x, temp, gamma, det, speed, sig, eps, shared, K = pars
    if law == 'native':
        blocks, states, _ = build(*pars, law)
        models = [local_model(pars, a) for a in states]
    elif law == 'frozen':
        known = local_model(pars, x)
        models = [known]*K
        blocks = [local_model(pars, x, first=True)]+models[1:]
    else:
        raise KeyError(law)
    first = local_model(pars, x, first=True)
    z, J = optimal(blocks, x0)
    ref = objective(blocks, x0, z)
    assert abs(J-ref)/(1.+J) < 1.e-9
    observed_scale = np.repeat(sig, 2)
    out = {}
    for method in methods:
        d, delta = x0, x0*0.
        dev = control = benefit = sse = 0.
        cap_hits = 0
        for k, (b, mod) in enumerate(zip(blocks, models)):
            n = K-k
            if method == 'sensor':
                u = z[k]*0.
            elif method == 'period':
                u = finite_control(mod, d, n, None if k else first)
            elif method == 'centered':
                off = observed_scale*(mod if k else first).q-.5*mod.r
                u = green_control(mod, d+off, n)
            else:
                u = green_control(mod, d, n, 'exact' if method == 'green' else method)
            if cap > 0. and AMP*np.linalg.norm(u) > cap:
                u = u*cap/(AMP*np.linalg.norm(u))
                cap_hits += 1
            diff = u-z[k]
            err = b.H@delta-b.C@diff
            delta = b.A@delta-b.B@diff
            control += diff@diff
            sse += err@err
            d, y = b.advance(d, u)
            dev += y@y+u@u
            benefit += (u@u)
        gap = (control+sse)/J
        assert abs(dev-J*(1.+gap))/(1.+dev) < 1.e-9
        out[method] = dict(J=J, gain_norm=J/(eps*eps*K**3), Ju=dev, gap=gap, cap_hits=cap_hits,
                           ctl=control/J, obs=sse/J, process=benefit)
    return out


def group(m, K, tau, count, seed, methods, starts, laws, cap=0.):
    d = draws(count, K, m, seed)
    shared = np.all(d[8][:, :, 0] == d[8][:, :, 1], axis=(1, 2))
    a = prep(d, m, tau)
    p = initial(a, AMP)[0]
    n = initial(a, -AMP)[0]
    rows = []
    for i in range(count):
        pars = parameters(d, i, m, tau, bool(shared[i]))
        for start in starts:
            if start == 'fixed':
                x = pars[1]
                x0 = np.zeros(4)
            elif start == 'local':
                x = pars[1]
                x0 = -real(a['v'][i])
            elif start == 'finite':
                x = .5*(p[i]+n[i])
                x0 = real(.5*(p[i]-n[i])/AMP)
            else:
                raise KeyError(start)
            t = (m, x, *pars[2:])
            for law in laws:
                out = evaluate(t, law, x0, cap, methods)
                for key, values in out.items():
                    rows.append(dict(m=m, K=K, tau=tau, la=K*tau, seed=seed, i=i,
                                shared=int(shared[i]), law=law, start=start, cap=cap,
                                method=key, **values))
    return rows


def summarize(rows, keys, metrics=('J', 'Ju', 'gap', 'ctl', 'obs')):
    g = {}
    for r in rows:
        idx = tuple(r[k] for k in keys)
        g.setdefault(idx, []).append(r)
    out = []
    for idx, tests in g.items():
        val = dict(zip(keys, idx))
        val['count'] = len(tests)
        for key in metrics:
            vals = np.array([v[key] for v in tests])
            val[key] = np.mean(vals)
            val[key+'_median'] = np.median(vals)
            val[key+'_p95'] = np.quantile(vals, .95)
            val[key+'_max'] = vals.max()
        val['ratio_means'] = sum(a['gap']*a['J'] for a in tests)/sum(a['J'] for a in tests)
        val['hit_rate'] = sum(a['cap_hits'] for a in tests)/sum(a['K'] for a in tests)
        out.append(val)
    return out


def finite():
    start = time.perf_counter()
    methods = ('sensor', 'average', 'end', 'green', 'centered', 'period')
    rows = []
    configurations = ((2, .36), (12, .03), (12, .36), (12, 1.), (48, 1.), (12, 8.64), (48, 34.56))
    for m in (1, 2, 3):
        for j, (K, la) in enumerate(configurations):
            seed = SEED+1000*m+100*j
            rows.extend(group(m, K, la/K, 64, seed, methods, ('fixed', 'finite'), ('native', 'frozen')))
            print('finite', m, K, la, len(rows), round(time.perf_counter()-start, 2), flush=True)
            if j % 3 == 0 or j+1 == len(configurations):
                save('etaudit_finite', rows)
                save('etaudit_finite_summary', summarize(rows, ('m','K','la','law','start','method')))
    return rows


def scaling():
    start = time.perf_counter()
    methods = ('green', 'centered', 'period', 'average')
    rows = []
    # Keep static design and initial data fixed over K in a panel.
    # draws samples all static quantities before any size-K arrays.
    for m in (3, 1):
        for name in ('lambda', 'tau'):
            for K in (8, 16, 32, 64, 128, 256, 512, 1024, 2048):
                tau = .36/K if name == 'lambda' else .36
                seed = SEED+20000+1000*m
                group_rows = group(m, K, tau, 6, seed, methods, ('local',), ('native', 'frozen'))
                for r in group_rows:
                    r.update(regime=name)
                rows.extend(group_rows)
                print('scaling', m, name, K, len(rows), round(time.perf_counter()-start, 2), flush=True)
                save('etaudit_scaling', rows)
                save('etaudit_scaling_summary', summarize(rows, ('m','K','regime','law','method')))
    return rows


if __name__ == '__main__':
    {'finite': finite, 'scaling': scaling}[sys.argv[1]]()
