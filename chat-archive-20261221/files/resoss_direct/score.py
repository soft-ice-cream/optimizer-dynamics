"""Score frozen policies from the trajectory-level test archives, without work/.

Rates are fractions except *_pct (percent) and *_pp (percentage points). The
paired differences always subtract the control from the calibrated main method.
Each replicate draws whole trajectories and recomputes the reference denominator.
"""
from data import OUT, H, np, write
from scipy.stats import beta

CONTROLS = ('legacy', 'refit', 'threshold', 'threshold40', 'threshold45',
            'threshold50', 'threshold55', 'direct273', 'splitfreq273',
            'constant', 'uncapped')
REPS = 3000
SEED = 205091


def cvar99(loss):
    """Mean of the largest 1% with the exact fractional boundary observation."""
    if not len(loss):
        return np.nan
    ordered = np.sort(loss)[::-1]
    k, rem = divmod(len(loss), 100)
    return (100 * ordered[:k].sum() + rem * ordered[k]) / len(loss)


def exact(k, n):
    """Two-sided pointwise 95% Clopper-Pearson limits, conditional on activation."""
    if n == 0:
        return np.nan, np.nan
    return (0. if k == 0 else beta.ppf(.025, k, n-k+1),
            1. if k == n else beta.ppf(.975, k+1, n-k))


def mean(x):
    return x.mean() if len(x) else np.nan


def summary(method, domain, stage, g, v, base, clean_base):
    # v columns are A, B, first (zero-based), relative scale, clean B,
    # number of moved points, point errors after and before calibration.
    a, b, t, s, cb, pts, bad, raw_bad = v.T
    n = len(base)
    if g < 0 or not np.isfinite(g) or not np.isfinite(v).all():
        raise ValueError('invalid inputs')
    used = (a > 0) & (g > 0)
    np.testing.assert_array_equal(used, (pts > 0) & (g > 0))
    x, cx = g * (g*a - 2*b), g * (g*a - 2*cb)
    xa, ca = x[used], cx[used]
    active = len(xa)
    wrong = int((xa > 0).sum())
    lo, hi = exact(wrong, active)
    point_count = int(pts[used].sum())
    errors = int((bad if stage == 'cal' else raw_bad)[used].sum())
    if np.any(x[~used] != 0) or not 0 <= errors <= point_count:
        raise ValueError('inconsistent movement indicators')
    row = dict(name=method, domain=domain, stage=stage, gamma=g, n=n, active=active,
               activation=active/n, effective=(x < 0).mean(), material=(x <= -.01).mean(),
               base=base.mean(), mse=(base+x).mean(), gain_pct=-100*x.mean()/base.mean(),
               wrong_n=wrong, wrong=mean(xa > 0), wrong_lo=lo, wrong_hi=hi, cvar99=cvar99(xa),
               excess=mean(np.maximum(xa - .02, 0.)), floor=mean(b[used] <= 0),
               mean_damage=mean(xa[xa > 0]), worst=max(xa, default=np.nan),
               point_count=point_count, point_error_n=errors, point_rate=point_count/(n*H),
               point_wrong=errors/point_count if point_count else np.nan,
               start_mean_1based=mean(t[used]+1), scale_mean=mean(s[used]*g),
               clean_base=clean_base.mean(), clean_mse=(clean_base+cx).mean(),
               clean_gain_pct=-100*cx.mean()/clean_base.mean(), clean_effective=(cx < 0).mean(),
               clean_wrong=mean(ca > 0), clean_cvar99=cvar99(ca))
    return row, x


def paired(domain, main, controls, deltas, base):
    """Paired trajectory percentile intervals conditional on the frozen policies."""
    rng = np.random.default_rng(SEED + domain)
    n = len(base)
    x = deltas[main]
    columns = [base]
    for m in controls:
        y = deltas[m]
        columns.extend([100.*(x < 0) - 100.*(y < 0),
                        100.*(x <= -.01) - 100.*(y <= -.01), x-y])
    observations = np.column_stack(columns)
    samples = np.empty((REPS+1, len(columns)))
    samples[0] = observations.mean(0)
    # Matrix of resampling counts shares each draw across all methods.
    for i in range(1, REPS+1, 64):
        size = min(64, REPS+1-i)
        ids = rng.integers(0, n, size=(size, n))
        counts = np.stack([np.bincount(row, minlength=n) for row in ids])
        samples[i:i+size] = (counts.astype(float) @ observations) / n
    rows = []
    for j, m in enumerate(controls):
        y = deltas[m]
        k = 1 + 3*j
        row = dict(main=main, control=m, domain=domain, n=n, reps=REPS, seed=SEED+domain,
                   new_success=int(((x < 0) & (y >= 0)).sum()),
                   lost_success=int(((x >= 0) & (y < 0)).sum()))
        values = dict(effective_pp=samples[:, k], material_pp=samples[:, k+1],
                      mse_diff=samples[:, k+2], gain_pp=-100*samples[:, k+2]/samples[:, 0])
        for name, vec in values.items():
            row[name] = vec[0]
            row[name+'_lo'], row[name+'_hi'] = np.quantile(vec[1:], [.025, .975])
        rows.append(row)
    return rows


def run(cfg, scales, main, controls, prefix=''):
    """Use results/{prefix}test{0,1}.npz, with per-method cap and gamma dictionaries."""
    controls = tuple(controls)
    if main not in cfg or any(m not in cfg for m in controls):
        raise KeyError('main and controls must be included in cfg')
    output = {k: [] for k in ('summary', 'paired', 'position', 'regime', 'amplitude')}
    for domain in (0, 1):
        with np.load(OUT/f'{prefix}test{domain}.npz') as data:
            base, clean = data['base'], data['clean_base']
            p, cut, mirror = data['pos'], data['cut'], data['mirror']
            strata = [('position', 'pos', value, p == value) for value in np.unique(p)]
            strata += [('regime', 'mirror', j, mirror == j) for j in (0, 1)]
            strata += [('regime', 'cut', label, mask) for label, mask in (
                ('immediate', cut == 0), ('early', (cut > 0) & (cut < H//2)),
                ('late', (cut >= H//2) & (cut < H)), ('never', cut == H))]
            deltas = {}
            for name in cfg:
                v = data[name]
                cap, g = cfg[name].get('cap', 1.), scales[name]['gamma']
                for stage, gamma in (('raw', cap), ('cal', g)):
                    row, x = summary(name, domain, stage, gamma, v, base, clean)
                    output['summary'].append(row)
                    if stage == 'cal':
                        deltas[name] = x
                    if name == main:
                        print(name, domain, stage, 'active, effective, material, gain%, wrong, cvar',
                              *[round(row[k], 6) for k in ('activation', 'effective', 'material',
                                                          'gain_pct', 'wrong', 'cvar99')], flush=True)
                for target, key, value, mask in strata:
                    if not mask.any():
                        continue
                    row, _ = summary(name, domain, 'cal', g, v[mask], base[mask], clean[mask])
                    output[target].append(dict(group=key, value=value, **row))
                amp, counts = np.unique(v[v[:, 0] > 0, 3], return_counts=True)
                for s, count in zip(amp, counts):
                    output['amplitude'].append(dict(name=name, domain=domain, relative=s,
                                                    raw=s*cap, calibrated=s*g, raw_count=count,
                                                    cal_count=count if g > 0 else 0))
            output['paired'].extend(paired(domain, main, controls, deltas, base))
    for key, rows in output.items():
        if rows:
            write(prefix+key, rows)
    return output


if __name__ == '__main__':
    from policy import config, scales
    run(config(), scales(), 'split273', CONTROLS)
