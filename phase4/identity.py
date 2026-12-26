"""Independent directional diagnostics for phase 4. Standard library only.

python -Bm phase4.identity --self-test
python -Bm phase4.identity --data phase4/cuda --out phase4/results
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path
from statistics import median


PANEL = [(arm, seed) for arm in 'WR' for seed in range(6801, 6809)]
PAIRS = tuple(combinations(range(4), 2))
ORDERS = tuple(permutations(range(4)))
TOL = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mean(xs):
    xs = list(xs)
    return math.fsum(xs)/len(xs)


def dot(x, y):
    return math.fsum(a*b for a, b in zip(x, y, strict=True))


def add(x, y, factor=1.):
    return tuple(a+factor*b for a, b in zip(x, y, strict=True))


def unit(x, fallback):
    n = math.hypot(*x)
    return tuple(v/n for v in x) if n > 1e-17 else fallback


def residual(x, basis):
    # Reorthogonalize to handle the near-collinearity of e and edecay.
    for _ in range(2):
        for v in basis:
            x = add(x, v, -dot(x, v))
    return x


def extend(basis, *columns):
    basis = list(basis)
    for x in columns:
        z = residual(x, basis)
        n = math.hypot(*z)
        if n > TOL*math.hypot(*x):
            basis.append(tuple(a/n for a in z))
    return basis


def pairwise(x, y):
    """Six unordered symmetric kernels. The six entries are dependent."""
    return [(dot(x[i], y[j])+dot(x[j], y[i]))/2 for i, j in PAIRS]


def variance4(kernels):
    # Opposite pairs are disjoint in the order 01,02,03,12,13,23.
    return mean(kernels)**2-mean(kernels[j]*kernels[5-j] for j in range(3))


def outside_energy(q, bases):
    """Estimate E ||M_j mu||^2. Draw j only defines the comparison space."""
    outside = [[residual(v, basis) for v in q] for basis in bases]
    return mean(dot(outside[j][i], outside[j][k]) for i, j, k in permutations(range(4), 3))


def determinant4(x, y, z):
    """Every monomial uses each independent draw exactly once."""
    return mean(dot(x[i], x[j])*dot(y[k], z[l])-dot(y[k], x[i])*dot(z[l], x[j])
                for i, j, k, l in ORDERS)


def two_preview(b, r, q, e, a, h):
    """First retain the planned 12 -> 34 split, then average all six diagnostic splits."""
    n = math.hypot(*b)
    s = unit(b, None)
    splits = []
    for i, j in PAIRS:
        k, l = (t for t in range(4) if t != i and t != j)
        space = extend([s], a[i], h[i], e[i], a[j], h[j], e[j])
        f = tuple(t/2 for t in add(q[i], q[j]))
        target = tuple(t/2 for t in add(q[k], q[l]))
        # The discarded component of the mean endpoint gradient is exactly zero.
        extra = residual(f, space)
        projection = add(f, extra, -1.)
        all_static = tuple(t/3 for t in add(b, add(h[i], h[j])))
        full, inside, ref = [unit(x, s) for x in (f, projection, all_static)]
        splits.append(dict(
            R_out2=r*r*dot(residual(q[k], space), residual(q[l], space)),
            J_out2=r/n*dot(target, extra),
            G2_inside=r*dot(target, add(inside, ref, -1.)),
            G2_outside=r*dot(target, add(full, inside, -1.)),
            G2_full_all=r*dot(target, add(full, ref, -1.))))
    result = {key: mean(x[key] for x in splits) for key in splits[0]}
    result.update({'first_'+k: v for k, v in splits[0].items()})
    for x in (splits[0], result):
        require(math.isclose(x['G2_inside']+x['G2_outside'], x['G2_full_all'],
                            rel_tol=1e-11, abs_tol=1e-15), 'two-preview mismatch')
    return result


def diagnostics(b, r, draws):
    """Unscaled CE units. Input vectors already lie in the common tangent space."""
    require(len(draws) == 4 and math.isfinite(r) and r >= 0., 'need four draws and r >= 0')
    n = math.hypot(*b)
    require(math.isfinite(n) and n > 1e-17, 'degenerate static vector')
    s = unit(b, None)
    has_decay = ['edecay' in d for d in draws]
    require(all(has_decay) or not any(has_decay), 'edecay missing on some draws')

    def column(name):
        values = [d[name] for d in draws]
        require(all(len(v) == len(b) and all(map(math.isfinite, v)) for v in values),
                f'invalid {name}')
        return values

    def difference(x, y):
        return [add(u, v, -1.) for u, v in zip(x, y, strict=True)]

    def tangent(x):
        return [residual(u, [s]) for u in x]

    q, e, a, h = (column(name) for name in ('q', 'e', 'a', 'h'))
    delta = difference(q, e)
    kq, ke, kd = map(tangent, (q, e, delta))

    def score(x):
        return r/n*mean(pairwise(kq, tangent(x)))

    out = dict(b_norm=n, J_start=score(a), J_shift=score(difference(e, a)),
               J=score(delta), J_total=score(q), J_h_minus_a=score(difference(h, a)),
               J_delta2=r/n*mean(pairwise(kd, kd)), J_end_delta=r/n*mean(pairwise(ke, kd)))
    bases = [extend([s], a[i], h[i], e[i]) for i in range(4)]
    outer = [residual(d, basis) for d, basis in zip(delta, bases, strict=True)]
    kernels = [r/n*k for k in pairwise(kq, outer)]
    out.update(J_out=mean(kernels), J_in=score(difference(delta, outer)),
               V_out=variance4(kernels), rank_min=min(map(len, bases)), rank_max=max(map(len, bases)))
    out['R_out'] = r*r*outside_energy(q, bases)
    out['R_in'] = r*n*out['J_total']-out['R_out']
    out['move2'] = mean(dot(v, v) for v in outer)/(n*n)
    if all(has_decay):
        ed = column('edecay')
        ext = [extend(bases[i], ed[i]) for i in range(4)]
        out.update(J_decay=score(difference(ed, e)), J_feedback=score(difference(q, ed)),
                   J_out_decay=score([residual(delta[i], ext[i]) for i in range(4)]),
                   R_out_decay=r*r*outside_energy(q, ext))
    else:
        out.update(J_decay=None, J_feedback=None, J_out_decay=None, R_out_decay=None)

    scale4 = r/n**3
    for label, x in (('h', h), ('a', a), ('e', e)):
        # J_x4 uses the mean of x in place of the fixed static direction.
        # Gram_x also removes s before testing the mean span of x.
        out[f'J_{label}4'] = scale4*determinant4(x, q, delta)
        out[f'Gram_{label}'] = scale4*determinant4(tangent(x), kq, kq)

    # Off-diagonal evaluations of one-preview policies. No tuning on any target draw.
    uq, ue, ua, uh = ([unit(v, s) for v in group] for group in (q, e, a, h))
    ref = [s]*4
    corr = [unit(add(b, d), s) for d in kd]
    aug = [unit(add(uh[i], outer[i], 1/n), s) for i in range(4)]
    for label, new, old in (('q_s', uq, ref), ('q_e', uq, ue), ('q_a', uq, ua),
                            ('q_h', uq, uh), ('corr_s', corr, ref), ('out_h', aug, uh)):
        out['G_'+label] = r*mean(pairwise(q, difference(new, old)))
    out.update(two_preview(b, r, q, e, a, h))

    require(all(v is None or math.isfinite(v) for v in out.values()), 'nonfinite result')
    scale = r/n*max(map(lambda x: math.hypot(*x), q))*max(
        math.hypot(*v) for v in q+e+a+h+delta)
    errors = [out['J_start']+out['J_shift']+out['J']-out['J_total'],
              out['J_delta2']+out['J_end_delta']-out['J'],
              out['J_out']+out['J_in']-out['J']]
    if all(has_decay):
        errors.append(out['J_decay']+out['J_feedback']-out['J'])
    out['closure_error'] = max(map(abs, errors))
    require(out['closure_error'] <= 1e-11*scale+1e-25, 'failed additive decomposition')
    return out


def read_panel(directory, partial):
    rows = []
    for arm, seed in PANEL:
        path = directory/f'conditional-{arm}-{seed}.json'
        try:
            d = json.loads(path.read_text(encoding='utf-8-sig'))
        except (FileNotFoundError, json.JSONDecodeError):
            if partial:
                continue
            raise
        if partial and len(d.get('draws', [])) < 4:
            continue
        require((d['arm'], d['seed']) == (arm, seed), f'{path}: wrong identity')
        require(len(d['b']) == 14 and 0 <= d['alpha'] <= .1, f'{path}: bad geometry')
        require(d.get('margin', 0.) >= -1e-14, f'{path}: sphere infeasible')
        draws = d['draws']
        for i, item in enumerate(draws):
            require(item.get('i', i) == i, f'{path}: unexpected ordering')
        if any('ids' in item for item in draws):
            require(len({item['ids'] for item in draws}) == 4, f'{path}: duplicate draw')
        meta = {k: d[k] for k in ('arm', 'seed', 'backend', 'alpha', 'r')}
        rows.append(dict(**meta, **diagnostics(d['b'], d['r'], draws)))
    require(len({row['backend'] for row in rows}) <= 1, 'mixed backends')
    return rows


def report(rows):
    if not rows:
        return '# 第四阶段的方向分解与单次预演对照\n\n尚无完整的四次重抽记录，全部 16 个起点待核验。\n'
    backend = rows[0]['backend'].upper()
    missing = [f'{a}-{s}' for a, s in PANEL if not any(
        (z['arm'], z['seed']) == (a, s) for z in rows)]
    lines = [
        '# 第四阶段的方向分解与单次预演对照',
        '',
        f'本表使用 {backend} 的 {len(rows)} 个完整起点。'
        '先在同一起点交叉计算，再对各初始化等权平均。W 与 R 分开列出。'
        '每个起点只有四次重抽。六个无序对和四个角色的 24 种排法都共享数据。',
        '',
        '缺少 ' + '、'.join(missing) + '。本表仅含已有起点。' if missing
        else '预设的 16 个起点均已计入。',
        '',
        '除另有说明，表内均值以百万分之一为单位。J 是方向转动的局部斜率，G 是固定规则的线性化收益差。'
        '四次乘积按固定尺度重标，量值不能直接当作损失改善。'
        '逐起点原始单位数据见 [identity.csv](identity.csv)，推导见 [判别说明](../IDENTIFY.md)。',
    ]

    def fmt(x, scale=1e6):
        return '—' if x is None else f'{x*scale:.5g}'

    def summary(group, key, scale):
        values = [z[key] for z in group if z[key] is not None]
        return fmt(mean(values), scale) if values else '—'

    def table(title, columns, text, scale=1e6):
        lines.extend(('', '## '+title, '', text, '',
                      '|组别|起点数|' + '|'.join(label for label, _ in columns) + '|',
                      '|---|---:|' + '---:|'*len(columns)))
        for arm in 'WR':
            group = [z for z in rows if z['arm'] == arm]
            if group:
                entries = [summary(group, key, scale) for _, key in columns]
                lines.append(f'|{arm}|{len(group)}|'+'|'.join(entries)+'|')

    table('起点、终点和沿途传播',
          [('起点 a', 'J_start'), ('终点变化 e−a', 'J_shift'), ('传播 J', 'J'),
           ('三项之和', 'J_total'), ('静态差 h−a', 'J_h_minus_a')],
          'a 与 e 使用完全相同的 400 张读出和增强。h 使用当次 3400 张图片的起点梯度。'
          '在同一边际抽样律下，h−a 项的总体期望为零。')
    table('传播项内部的三个分法',
          [('直接衰减', 'J_decay'), ('梯度反馈', 'J_feedback'), ('传播自身', 'J_delta2'),
           ('与终点交叉', 'J_end_delta'), ('参照空间内', 'J_in'), ('空间外', 'J_out'),
           ('扩展后空间外', 'J_out_decay')],
          '每两列为一组，前三组各自加总为 J。参照空间由预留静态方向及同一次预演的 a、h、e 张成。'
          '最后一列再加入仅传播解耦衰减的终点方向。缺少衰减向量时相关列用横线表示。')
    table('参照空间内外的响应能量',
          [('单次空间内', 'R_in'), ('单次空间外', 'R_out'), ('扩展后空间外', 'R_out_decay'),
           ('两次空间外', 'R_out2')],
          '这一表使用平方单位，数值乘 10⁻¹² 得交叉熵的平方。用一次或两次重抽确定参照空间，'
          '另两次重抽交叉估计条件均值在其中和其外的分量。空间内已排除固定静态方向。'
          '空间外能量为正时仍需看传播修正是否指向有利的一侧。样本估计可能为负。', 1e12)
    table('四次独立重抽的总体均值诊断',
          [('用 h 代替静态参照', 'J_h4'), ('用 a 代替静态参照', 'J_a4'),
           ('用 e 代替静态参照', 'J_e4'), ('Gram e', 'Gram_e'),
           ('Gram h', 'Gram_h'), ('Gram a', 'Gram_a')],
          '前三列按相应总体均值方向去除平行分量，并保留该均值的平方权重。'
          'Gram 各列分别检查去掉固定静态方向和一个总体均值方向后的剩余能量。'
          '后三列和以 e 为参照的一列在总体上非负，单次无偏估计可以为负。')
    table('单次预演规则在另一条轨迹上的表现',
          [('q 对 s', 'G_q_s'), ('q 对 a', 'G_q_a'), ('q 对 h', 'G_q_h'),
           ('q 对 e', 'G_q_e'), ('修正 s 对 s', 'G_corr_s'), ('h 加正交残差对 h', 'G_out_h')],
          '正值有利于前者。各方向先归一化，再用另一条轨迹的完整导数评价。'
          '两个修正都按固定系数 1 计算。这些是额外的一阶诊断，与用前两次选向、后两次重放的实际损失分开。')
    table('两次预演的 full 相对 all 的一阶收益',
          [('原划分空间内', 'first_G2_inside'), ('原划分空间外', 'first_G2_outside'),
           ('原划分总差', 'first_G2_full_all'), ('六划分空间内', 'G2_inside'),
           ('六划分空间外', 'G2_outside'), ('六划分总差', 'G2_full_all')],
          '原划分用前两次预演构造动作，后两次导数评价。六划分对所有选取两次预演的方式求平均。'
          '先把 full 投影到两次预演给出的参照空间再归一化。空间内项是此方向相对 all 的收益，'
          '空间外项是恢复 full 后的额外收益。投影系数仍依赖完整反扫，无法据此推断廉价方法能达到同样的结果。')
    lines.extend(('', '## 跨起点的稳定性', '',
                  '正值数按起点计。末两列在每次去掉一个起点后重算均值，描述对个别起点的依赖。'
                  '这些范围不代表置信区间。', '',
                  '|组别|统计量|均值|中位数|正值数|剔除后最小|剔除后最大|',
                  '|---|---|---:|---:|---:|---:|---:|'))
    for arm in 'WR':
        group = [z for z in rows if z['arm'] == arm]
        if not group:
            continue
        for name in ('J', 'J_out', 'J_h4', 'Gram_e', 'G_q_e', 'G_q_h', 'G_out_h',
                     'J_out2', 'first_G2_outside', 'G2_outside'):
            y = [z[name] for z in group]
            leave = [mean(y[:j]+y[j+1:]) for j in range(len(y))] if len(y) > 1 else [None]
            lines.append(f'|{arm}|{name}|{fmt(mean(y))}|{fmt(median(y))}|'
                         f'{sum(t > 0 for t in y)}/{len(y)}|{fmt(min(leave))}|{fmt(max(leave))}|')
    lines.extend(('', '## 核验', '',
                  f'逐起点分解最大绝对残差为 {max(z["closure_error"] for z in rows):.3g}（原始单位）。'
                  f'参照空间最小和最大维数分别为 {min(z["rank_min"] for z in rows)} 和 '
                  f'{max(z["rank_max"] for z in rows)}。'
                  '四次乘积不除以估出的随机范数，也不把负估计截零。'
                  '本表不能证明沿途传播不可由其他廉价方法替代，也不能替代有限步对照。'))
    return '\n'.join(lines)+'\n'


def process(directory: Path, out: Path, partial=False):
    """Read one backend, writing only identity.csv and identity.md in out."""
    rows = read_panel(Path(directory), partial)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'identity.csv').open('w', encoding='utf-8', newline='') as f:
        fields = list(rows[0]) if rows else ['arm', 'seed', 'backend', 'alpha', 'r']
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (out/'identity.md').write_text(report(rows), encoding='utf-8', newline='\n')
    return rows


def self_test():
    """Enumerate finite-support laws in memory, including rank-deficient cases."""
    def near(a, b):
        require(math.isclose(a, b, abs_tol=2e-12, rel_tol=2e-12), f'{a} != {b}')

    s = (1., 0., 0.)
    t = (1., 1., 0.)

    def constant(q, e, a=s):
        return diagnostics(s, 1., [dict(q=q, e=e, a=a, h=a, edecay=e)]*4)

    near(constant(t, t, t)['J_start'], 1.)
    near(constant(t, t)['J_shift'], 1.)
    scale_only = constant((2., 2., 0.), t)
    near(scale_only['J'], 2.)
    near(scale_only['J_out'], 0.)
    near(scale_only['G_q_e'], 0.)
    noisy_reference = constant(t, (2., 0., 0.), (0., 1., 0.))
    near(noisy_reference['J'], 1.)
    near(noisy_reference['J_h4'], -1.)
    new_axis = constant((1., 1., 1.), t)
    near(new_axis['Gram_e'], 1.)
    near(new_axis['J_out'], 1.)
    near(new_axis['G_q_e'], math.sqrt(3)-math.sqrt(2))
    near(new_axis['R_out2'], 1.)
    near(new_axis['J_out2'], 1.)
    near(new_axis['G2_inside'], math.sqrt(2)-1.)
    near(new_axis['G2_outside'], math.sqrt(3)-math.sqrt(2))

    def all_sequences(make):
        return [diagnostics(s, 1., [make(t) for t in signs])
                for signs in product((-1., 1.), repeat=4)]

    def expected(rows, key):
        return mean(z[key] for z in rows)

    # No new mean direction. On a single preview, q still corrects endpoint noise.
    noisy = all_sequences(lambda sign: dict(q=t, e=(1., 1., sign), a=s, h=s))
    near(expected(noisy, 'Gram_e'), 0.)
    near(expected(noisy, 'J'), 0.)
    near(expected(noisy, 'J_out'), .5)
    near(expected(noisy, 'R_out'), .5)
    near(expected(noisy, 'R_out2'), .25)

    # A positive aggregate slope can coexist with an unhelpful residual.
    reverse = all_sequences(lambda sign: dict(
        q=(1., 1.+2*sign, 0.), e=(1., 1., 0.) if sign > 0 else (1., 0., 1.), a=s, h=s))
    near(expected(reverse, 'J'), .5)
    near(expected(reverse, 'J_out'), -.5)
    near(expected(reverse, 'R_out'), .5)
    near(expected(reverse, 'G_out_h'), -.5)

    # A positive derivative can become a loss after a finite rotation.
    swing = all_sequences(lambda sign: dict(q=(1., 1.+10*sign, 0.), e=s, a=s, h=s))
    near(expected(swing, 'J'), 1.)
    near(expected(swing, 'G_corr_s'), (12/math.sqrt(122)-8/math.sqrt(82))/2-1)
    require(expected(swing, 'G_corr_s') < 0., 'swing must favor the static direction')

    # Mean Ke = mean Kq. Reusing two draws within a determinant would give +1.
    law = all_sequences(lambda sign: dict(
        q=(1., 1., sign), e=(1., 1.+sign, 0.), a=s, h=(2.+sign, 1., -sign)))
    near(expected(law, 'Gram_e'), 0.)
    near(min(z['Gram_e'] for z in law), -2.)
    near(expected(law, 'J_h4'), 0.)
    near(expected(law, 'J_e4'), 0.)

    # Full rank in the mean, random ranks within draws, non-unit reference norm.
    def make(sign):
        return dict(q=(1., 1., 2.+sign), e=(1., 1.+sign, 0.), a=s,
                    h=(2.+sign, 1., -2*sign), edecay=(1., 1.+sign, sign/4))

    cases = [diagnostics((2., 0., 0.), .25, [make(t) for t in signs])
             for signs in product((-1., 1.), repeat=4)]
    # g=(2,1,0), mu=(1,1,2), d=(0,0,2). The two scale factors are 1/8 and 1/32.
    near(expected(cases, 'J'), 4/8)
    near(expected(cases, 'J_h4'), 20/32)
    near(expected(cases, 'Gram_e'), 4/32)
    near(expected(cases, 'Gram_h'), 4/32)
    near(expected(cases, 'J_e4'), 8/32)
    m = expected(cases, 'J_out')
    near(expected(cases, 'V_out'), mean((z['J_out']-m)**2 for z in cases))
    signs = all_sequences(lambda z: dict(q=(1., z, 0.), e=s, a=s, h=s))
    near(expected(signs, 'V_out'), 1/6)
    near(min(z['V_out'] for z in signs), -8/9)

    # Control variate example. Both policies have the same local slope.
    controls = [dict(q=(1., 1.-z, 0.), e=s, a=(1., z, 0.), h=s) for z in (-1., 1.)]
    for gamma, gain in ((0., (1+3/math.sqrt(5))/2-1), (1., math.sqrt(2)-1)):
        def correction(draw):
            x = add(draw['q'], draw['e'], -1)
            z = add(draw['h'], draw['a'], -1)
            return residual(add(x, z, -gamma), [s])
        future = list(product(controls, repeat=2))
        near(mean(dot(v['q'], correction(w)) for v, w in future), 1.)
        near(mean(dot(v['q'], add(unit(add(s, correction(w)), s), s, -1))
                  for v, w in future), gain)

    # Fixed initial phase, noise uniform over two opposite kicks in angle.
    for angle in (0., math.pi/3, math.pi/2):
        vectors = [(3., 4.*math.cos(angle), 4.*math.sin(t*angle)) for t in (-1., 1.)]
        phase_mean = tuple(map(mean, zip(*vectors, strict=True)))
        near(math.hypot(*phase_mean)-3., math.hypot(3., 4.*math.cos(angle))-3.)
        near(mean(dot(u[1:], v[1:]) for u, v in product(vectors, repeat=2)),
             16.*math.cos(angle)**2)
    sample = [dict(arm='W', backend='cpu', seed=6801, **cases[0])]
    require('6802' in report(sample), 'partial coverage not reported')
    return dict(positive_J=expected(swing, 'J'), negative_G=expected(swing, 'G_corr_s'),
                zero_Gram=expected(noisy, 'Gram_e'), positive_out=expected(noisy, 'J_out'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--partial', action='store_true')
    p.add_argument('--self-test', '--test', action='store_true')
    args = p.parse_args()
    if bool(args.data) != bool(args.out) or (args.partial and args.data is None):
        p.error('use --data and --out together')
    if args.self_test or args.data is None:
        print('identity checks passed', json.dumps(self_test(), allow_nan=False))
    if args.data is not None:
        rows = process(args.data, args.out, args.partial)
        print(len(rows), 'records from', rows[0]['backend'] if rows else args.data)


if __name__ == '__main__':
    main()
