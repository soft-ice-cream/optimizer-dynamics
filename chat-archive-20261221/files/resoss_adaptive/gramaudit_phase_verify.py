"""Read-only replay of the four transition trials, with one verification output.

Run in resoss_adaptive after all workers and summaries. Existing trial seeds
are replayed, never replaced. No new independent experimental samples.
"""
from common import HERE, table, save, np
import re
from urllib.parse import urlsplit, unquote
from scipy.special import stdtr, bdtr
import gramaudit_phase_trial as a
import gramaudit_phase_order_trial as b
import gramaudit_phase_prior_trial as c
import gramaudit_skew_trial as d

DOCS = [
    "有限端点配对独立复核.md",
    "Gram矩与反号配对独立复核.md",
    "传感器后验与二点最优校正.md",
    "共振激励的条件反射.md",
    "固定神经特征的反射风险.md",
    "六点条件校正与神经梯度独立复核.md",
    "条件矩匹配与确定性节点.md",
    "偏斜先验的条件配对与真实风险.md",
    "三点高斯导数校正.md",
    "双增益三点秩下界与校正.md",
    "共振相位边际梯度与经验风险独立复核.md",
    "弱钟二阶随机平均与真实风险.md",
    "弱钟非高斯密度与四阶累积量.md",
    "弱钟二阶对照方案.md",
    "弱钟解析校正独立方案.md",
    "弱钟非高斯密度独立方案.md"
]
EXCLUDE = set(('physical angular fit shared old quadratic_slow quadratic_micro '
               'plan_slow plan_response plan_micro applied').split())


def sources():
    code = sorted([*HERE.glob('etaudit_*.py'), *HERE.glob('gramaudit_*.py')])
    for path in code:
        compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec')
    links = 0
    sites = set()
    for doc in DOCS:
        docfile = HERE / doc
        text = docfile.read_text(encoding='utf8')
        assert text.count(chr(96)) % 2 == 0, doc
        for pair in ('[]', '()'):
            opening, closing = [len(re.findall(r'(?<!\\)\\'+re.escape(k), text)) for k in pair]
            assert opening == closing, (doc, pair)
        for ref in re.findall(r'\[[^\]\n]{0,200}\]\(([^)\n]+)\)', text):
            url = urlsplit(ref)
            if url.scheme:
                assert url.scheme in ('http', 'https') and url.netloc and url.path, ref
                sites.add(ref)
            else:
                assert (docfile.parent / unquote(url.path)).is_file(), (doc, ref)
                links += 1
    print('compilation', len(code), 'notes', len(DOCS), 'links', links,
          'unique external URLs (syntax only)', len(sites))
    return dict(python_files=len(code), documents=len(DOCS), local_links=links,
                external_urls_syntax_only=len(sites))


def replay(stage):
    meta = b.prepared(8, 'finite')
    if stage == 0:
        return a.execute(meta, meta['clock'], 1, 0)
    if stage == 1:
        return b.execute(meta, 1, 0)
    if stage == 2:
        meta['fixed'] = c.corrected(meta)[0]
        return c.execute(meta, 0, 0)
    return d.execute(d.setup_case(1), 1, 0)


def row_key(row):
    return int(row['i']), int(row['j']), int(row.get('n', 0)), row.get('method', row.get('baseline'))


def checked_equal(old, new):
    assert set(old) == set(new)
    diffs = []
    for key in set(old) - EXCLUDE:
        x, y = old[key], new[key]
        if isinstance(y, str):
            assert x == y, (key, x, y)
        else:
            err = abs(float(x) - float(y)) / (1. + abs(float(x)))
            assert np.isfinite(err) and err < 1.e-9, (key, x, y)
            diffs.append(err)
    return max(diffs), len(diffs)


def scores(stage):
    if stage == 3:
        return tuple((s, s + '_', s + '_gain', s + '_p_') for s in
                     ('cv', 'paired', 'direct', 'single_cv'))
    cols = [('cv', '', 'gain', 'p_')]
    for tag, label in [('raw', 'direct'), ('slow', 'slow')][:1 if stage == 0 else 2]:
        cols.append((tag, label + '_', label + ('_gain' if stage == 2 else ''),
                     label + ('_p_' if stage == 2 else '_')))
    return cols


def moments(arr):
    mean = arr.mean()
    se = arr.std(ddof=1) / np.sqrt(len(arr))
    w, l = int(np.sum(arr > 0.)), int(np.sum(arr < 0.))
    assert se > 0.
    t = 2. * stdtr(len(arr) - 1, -abs(mean) / se)
    sign = min(1., 2. * bdtr(min(w, l), w + l, .5))
    return mean, se, w, l, t, sign


def adjusted(values):
    order = np.argsort(values)
    raw = np.array(values)[order] * np.arange(len(order), 0, -1)
    return np.minimum(1., np.maximum.accumulate(raw))[np.argsort(order)]


def audit(stage, name, jobs, sizes, used, pilots):
    rawname = name + ('_trial' if stage == 0 else '')
    data = {}
    groups = {}
    labels = {}
    seen = set()
    keyfunc = (a.keys, b.key_for, c.seed, d.seed)[stage]
    offsets = [*range(4), *range(10, 18)] if stage < 2 else range(10 if stage == 2 else 4)
    cases, reps = jobs
    for worker in (0, 1):
        for row in table(rawname + '_' + str(worker)):
            key = row_key(row)
            i, j, n, method = key
            k = int(row['seed'])
            assert 0 <= i < cases and 0 <= j < reps and j % 2 == worker
            assert k == keyfunc(i, j) and key not in data
            data[key] = row
            labels.setdefault((i, j), set()).add((n, method))
            if k not in seen:
                added = {k + t for t in offsets}
                assert not (added & used)
                used.update(added)
                seen.add(k)
    assert len(seen) == len(labels) == cases * reps
    assert all(q == sizes for q in labels.values())
    for row in table(rawname + '_pilot'):
        i, j, n, method = row_key(row)
        k = int(row['seed'])
        assert k == keyfunc(i, j, True)
        pilots.update({k + t for t in offsets})
    assert not (used & pilots)
    checks = replay(stage)
    assert {row_key(r)[2:] for r in checks} == sizes
    matched = [checked_equal(data[row_key(r)], r) for r in checks]

    def col(i, n, method, tag):
        key = i, n, method, tag
        if key not in groups:
            groups[key] = np.asarray([float(data[i, j, n, method][tag]) for j in range(reps)])
        return groups[key]

    means = table(name + '_means')
    meanchecks = set()
    maxerr = 0.
    for row in means:
        i, _, n, method = row_key(dict(row, j=0))
        assert (i, n, method) not in meanchecks
        meanchecks.add((i, n, method))
        for tag, _, _, _ in scores(stage):
            arr = col(i, n, method, tag)
            for key, expected in ((tag, arr.mean()), (tag + '_se', arr.std(ddof=1) / np.sqrt(reps))):
                diff = abs(float(row[key]) - expected)
                assert diff < 1.e-12
                maxerr = max(maxerr, diff)
    assert meanchecks == {(i, n, s) for i in range(cases) for n, s in sizes}

    tests = table(name + '_tests')
    assert len(tests) == (250, 330, 50, 70)[stage]
    done = set()
    for row in tests:
        i, n = int(row['i']), int(row.get('n', 0))
        method = row.get('method', 'edge')
        identity = (i, n, method, row['baseline'])
        assert identity not in done
        done.add(identity)
    scans = 0
    for family in sorted({r['family'] for r in tests}):
        family_rows = [r for r in tests if r['family'] == family]
        for tag, lead, gain, prefix in scores(stage):
            pt, ps = [], []
            for row in family_rows:
                i, n = int(row['i']), int(row.get('n', 0))
                arr = col(i, n, row['baseline'], tag)
                if stage != 3:
                    arr = arr - col(i, 512 if stage == 2 else n, row['method'], tag)
                mean, se, w, l, t, z = moments(arr)
                assert w == int(row[lead + 'wins']) and l == int(row[lead + 'losses'])
                for key, value in ((gain, mean), (lead + 'se', se),
                                   (prefix + 't', t), (prefix + 'sign', z)):
                    err = abs(value - float(row[key]))
                    assert err < 1.e-10, (name, key, err)
                    maxerr = max(maxerr, err)
                pt.append(t)
                ps.append(z)
                scans += 1
            for suffix, p in [('t', pt), ('sign', ps)]:
                expected = [float(row[prefix + suffix + '_holm']) for row in family_rows]
                err = np.max(abs(adjusted(p) - expected))
                assert err < 1.e-10
                maxerr = max(maxerr, err)

    out = dict(stage=name, training_or_evaluation_groups=len(labels), random_seeds=len(seen)*len(offsets),
               rows=len(data), replay_rows=len(checks), replay_numeric_values=sum(v for _, v in matched),
               max_scaled_replay_difference=max(e for e, _ in matched),
               means=len(means), contrasts=len(tests), score_comparisons=scans, max_stat_difference=maxerr)
    print(out, flush=True)
    return out


def main():
    if not __debug__:
        raise RuntimeError('Run without -O. This audit requires assertions.')
    meta = sources()
    used, pilots = set(), set()
    phases = [
        ('gramaudit_phase', (20, 48), {(n, k) for n in (128, 512) for k in a.METHODS}),
        ('gramaudit_phase_order', (10, 64), {(n, k) for n in (128, 512) for k in b.METHODS}),
        ('gramaudit_phase_prior', (5, 96), {(n, k) for n in (128, 512)
                                           for k in c.TRAINED + (c.PRIORS if n == 512 else ())}),
        ('gramaudit_skew', (10, 64), {(0, k) for k in d.NAMES})]
    rows = [audit(stage, name, jobs, sizes, used, pilots)
            for stage, (name, jobs, sizes) in enumerate(phases)]
    assert len(used) == 26560 and not used & pilots
    print('distinct main seeds', len(used), 'pilot seeds excluded', len(pilots))
    save('gramaudit_phase_verify', [dict(r, **meta) for r in rows])


if __name__ == '__main__':
    main()
