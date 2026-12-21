"""Replay central decisions, costs, variances, and retrospective simplex minima."""
from label_control import *
from label_fit import budget
from common import table, read
from scipy.stats import t as tdist

P = METHODS[:5]


def optimum(C, cols):
    """Unregularized empirical optimum on probe data. For diagnosis, never used in training."""
    choices = []
    for mask in range(1, 1 << len(cols)):
        idx = [c for j, c in enumerate(cols) if (mask >> j) & 1]
        S = C[np.ix_(idx, idx)]
        z = np.linalg.solve(S, np.ones(len(idx)))
        if z.min() < 0.:
            continue
        a = np.zeros(len(C))
        a[idx] = z / z.sum()
        choices.append((a @ C @ a, a))
    v, a = min(choices, key=lambda q: q[0])
    assert (C @ a)[list(cols)].min() >= v - 1.e-10 * (1. + np.linalg.norm(C))
    return float(v), a


def audit_training():
    T = {(r['case'], r['law'], int(r['rep']), r['key']): r for r in table('label_training')}
    G = {(r['case'], r['law'], int(r['rep']), r['key'], r['point']): r for r in table('label_variance')}
    assert len(T) == 3*2*REPS*len(METHODS) and len(G) == 2*len(T)
    report = []
    cov_diag = []
    low = np.inf
    max_error = 0.
    for name, eps, lam, n in CASES:
        with np.load(ROOT/f'label_cov_{name}.npz', allow_pickle=False) as obj:
            C = {k: obj[k] for k in obj.files}
        low = min(low, np.linalg.eigvalsh(np.stack(list(C.values()))).min())
        for law in LAWS:
            for point in ('init', 'trained'):
                a0 = []
                for j in range(REPS):
                    p = law + '__' + str(j) + '__'
                    c = C[p+point]
                    d = c.diagonal()
                    e = C[p+'pilot']
                    h = C[p+'pilot_hp']
                    gamma = min(d)
                    best, weights = optimum(c, (0, 1, 2))
                    partial, hp = optimum(c, (0, 2))
                    a0.append(dict(case=name, law=law, rep=j, point=point,
                        ph_vs_hard=d[2]/d[0], pm_vs_hard=d[1]/d[0],
                        best_vs_best_pure=best/gamma, hp_vs_best_hp=partial/min(d[0],d[2]),
                        best_hard=weights[0], best_measurement=weights[1], best_path=weights[2],
                        hp_hard=hp[0], hp_path=hp[2]))
                    for key, expect in zip(METHODS,[*UNITS, minimum(e), pair_coeff(h), *UNITS]):
                        info = T[name,law,j,key]
                        a = np.array([float(info[k]) for k in METHODS[:3]])
                        assert abs(a - expect).max() < 1.e-10 and a.min() >= 0.
                        assert abs(a.sum()-1.) < 1.e-13
                        n_in, n_p, count = budget(law,key)
                        assert (n_in,n_p,count) == tuple(int(info[k]) for k in ('inputs','pilot_inputs','paths'))
                        g = G[name,law,j,key,point]
                        variance = float(a @ c @ a)
                        for k, value in [('trace', variance), ('cost_adjusted', variance*len(WEIGHTS[law])/n_in),
                                         ('unscaled', variance*(eps*lam*lam/.06)**4)]:
                            max_error = max(max_error, abs(value-float(g[k])))
                cov_diag.extend(a0)
                for key in P:
                    tc = [T[name,law,j,key] for j in range(REPS)]
                    gc = [G[name,law,j,key,point] for j in range(REPS)]
                    tr = [float(r['trace']) for r in gc]
                    adj = [float(r['cost_adjusted']) for r in gc]
                    report.append(dict(case=name, law=law, point=point, key=key, trace=np.mean(tr),
                                cost_adjusted=np.mean(adj), sd=np.std(adj,ddof=1),
                                hard=np.mean([float(r['hard']) for r in tc]),
                                measurement=np.mean([float(r['measurement']) for r in tc]),
                                path=np.mean([float(r['path']) for r in tc])))
    assert low >= -1.e-10 and max_error < 1.e-10
    save('label_gradient_summary', report)
    save('label_gradient_minimum', cov_diag)
    return dict(min_eig=low, grad_error=max_error, fits=len(T), variances=len(G))


def audit_test():
    rows = {(r['case'],r['key']):r for r in table('label_results')}
    assert len(rows) == len(CASES)*(2+len(LAWS)*REPS*len(METHODS))
    seeds = set()
    maxerr = 0.
    for name, eps, lam, n in CASES:
        with np.load(ROOT/f'label_scores_{name}.npz',allow_pickle=False) as d:
            x0, x1, x2 = d['scores']
            names = list(d['keys'])
            assert len(x0) == 1024 and int(d['k']) == 51 and int(d['n']) == n
            assert all(np.isfinite(a).all() for a in (x0,x1,x2))
            for s in d['seeds']:
                assert 936000000 <= s < 939000000
                block = {int(s)+k for k in (0,1,2,8,9)}
                assert not seeds.intersection(block)
                seeds.update(block)
        v = -np.partition(-x0,50,axis=0)[50]
        for j,k in enumerate(names):
            actual = (v[j],np.mean(x1[:,j]>v[j]),np.mean(x2[:,j]>v[j]))
            q = rows[name,k]
            expected = tuple(float(q[t]) for t in ('threshold','false_positive','power'))
            maxerr = max(maxerr,max(abs(a-b) for a,b in zip(actual,expected)))
    def series(case, law, key):
        return np.array([float(rows[case, f'{law}__{j}__{key}']['power']) for j in range(REPS)])
    tests = []
    for r in table('label_differences'):
        case, law = r['case'],r['law']
        if law == 'cross':
            delta = series(case,'triple',r['key'].split('_',1)[1])-series(case,'independent',r['other'].split('_',1)[1])
        else:
            delta = series(case,law,r['key'])-series(case,law,r['other'])
        sd = np.std(delta,ddof=1)
        p = 2.*tdist.sf(abs(delta.mean())*np.sqrt(REPS)/sd,REPS-1) if sd>0 else float(delta.mean()==0.)
        maxerr = max(maxerr, abs(float(r['delta'])-delta.mean()), abs(float(r['p'])-p))
        if r['primary']=='1':
            tests.append((p, float(r['holm'])))
    assert len(tests)==30
    tests.sort()
    adj = np.minimum(1., np.maximum.accumulate(np.array([a for a,b in tests])*np.arange(len(tests),0,-1)))
    maxerr = max(maxerr, abs(adj-np.array([b for a,b in tests])).max())
    assert maxerr < 1.e-10
    return dict(decisions_checked=len(rows), max_test_error=maxerr, primary=len(tests), seed_values=len(seeds))


def audit_cross():
    """Check cross-fit coefficients, decisions, p-values, and the fold-overlap bound terms."""
    rows = table('label_cross_training')
    base = {(r['case'],r['key']):float(r['power']) for r in table('label_results')}
    test = {(r['case'],r['key']):r for r in table('label_cross_results')}
    metrics = []
    error = 0.
    for case, _, _, n in CASES:
        with np.load(ROOT/f'label_cov_{case}.npz',allow_pickle=False) as obj:
            V = {k:obj[k] for k in obj.files}
        with np.load(ROOT/f'label_cross_cov_{case}.npz',allow_pickle=False) as obj:
            pilot = {k:obj[k] for k in obj.files}
        with np.load(ROOT/f'label_cross_scores_{case}.npz',allow_pickle=False) as obj:
            ref,u,v = obj['scores']
            names = list(obj['keys'])
            k = -np.partition(-ref,50,axis=0)[50]
            for j,name in enumerate(names):
                r=test[case,name]
                for field,value in [('threshold',k[j]),('power',(v[:,j]>k[j]).mean()),
                                    ('false_positive',(u[:,j]>k[j]).mean())]:
                    error=max(error,abs(float(r[field])-value))
        for r in rows:
            if r['case']!=case:
                continue
            law, rep, key = r['law'], r['rep'], r['key']
            stem = f'{law}__{rep}__'
            Va,Vb = pilot[stem+key]
            solver = minimum if key=='cross_mix' else pair_coeff
            a,b = solver(Va),solver(Vb)
            for i,z in enumerate((a,b)):
                e = abs(z-np.array([float(r[f'{col}_{i}']) for col in METHODS[:3]])).max()
                error=max(error, e, float(r['error']))
            g = int(r['groups'])
            assert g == 2*int(r['per_fold'])
            factor = 3 if law=='independent' and key=='cross_mix' else 1
            assert int(r['paths'])==int(r['inputs'])*factor==6144
            C = V[stem+'init']
            raw = (a@C@a + b@C@b)*.5
            spread = .5*(a-b)@C@(a-b)
            # Reference is the best *named* single label by sampling law at initialization.
            target = 0 if law=='triple' else 2
            direct = C[target,target]/(6144//len(WEIGHTS[law]))
            metrics.append(dict(case=case,law=law,key=key,rep=rep,
                                raw=raw/g,spread=spread/g,direct=direct,inputs=r['inputs']))
    assert len(rows)==len(test)==120
    save('label_cross_gradient',metrics)
    pairs=[]
    for row in table('label_cross_differences'):
        def key(j,name):return row['case'],f"{row['law']}__{j}__{name}"
        d=np.array([float(test[key(j,row['key'])]['power'])-base[key(j,row['other'])] for j in range(REPS)])
        sd=d.std(ddof=1)
        p=2.*tdist.sf(abs(d.mean())*np.sqrt(REPS)/sd,REPS-1) if sd>0 else float(d.mean()==0.)
        error=max(error,abs(d.mean()-float(row['delta'])),abs(p-float(row['p'])))
        pairs.append((p,float(row['holm'])))
    pairs.sort()
    assert len(pairs)==42
    h=np.minimum(1.,np.maximum.accumulate(np.array([p for p,h in pairs])*np.arange(len(pairs),0,-1)))
    error=max(error,abs(h-np.array([v for p,v in pairs])).max())
    assert error<1.e-10
    return dict(cross_fits=len(test),cross_error=error,cross_tests=len(pairs))


if __name__ == '__main__':
    results = {**audit_training(), **audit_test()}
    if (ROOT/'label_cross_differences.csv').exists():
        results.update(audit_cross())
    record('label_audit',results)
    print(results)
