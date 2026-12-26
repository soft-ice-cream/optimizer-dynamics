"""Read one backend only. python -Bm phase3.report --data phase3/cuda --out phase3/results"""
from collections import Counter
import argparse
import csv
import functools
import hashlib
import itertools
import json
import sys
import math
from pathlib import Path
from statistics import median

from phase3.audit import audit, require, unit, dot, norm, reject, add

PRIMARY = ('base', 'now', 'pool', 'time', 'end', 'random')
OTHERS = PRIMARY+('external', 'minus', 'poolminus')
DECISIONS = ('full', 'now', 'pool', 'time', 'end', 'external', 'random')
LABEL = dict(base='原步', full='完整动力学', now='静态 A', pool='静态同样本', time='静态等时',
             end='预演终点', external='删分母反馈', random='等角随机', minus='完整反号', poolminus='同样本反号')
UNITS = {'W':'预热 AdamW', 'R':'RAdam', 'P':'提前大步长参照'}
CELLS = ('VA', 'VB', 'RA', 'RB')
PANEL = [(arm, seed) for arm in 'WRP' for seed in range(6701, 6703 if arm == 'P' else 6709)]


def mean(v):
    v = list(v)
    return math.fsum(v)/len(v)


def dump(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: format(v, '.12g') if type(v) is float else v for k, v in row.items()})


@functools.lru_cache(maxsize=None)
def bootstrap_counts(n):
    # n^n equiprobable ordered resamples, compressed to multiplicity vectors.
    counts = []
    for sample in itertools.combinations_with_replacement(range(n), n):
        c = Counter(sample)
        weight = math.factorial(n)//math.prod(math.factorial(k) for k in c.values())
        counts.append((tuple(c.get(i, 0) for i in range(n)), weight))
    assert sum(w for _, w in counts) == n**n
    return counts


def resample_interval(values):
    n = len(values)
    ordered = sorted((math.fsum(x*y for x, y in zip(c, values, strict=True))/n, w)
                     for c, w in bootstrap_counts(n))
    def quantile(k):
        count = 0
        for x, weight in ordered:
            count += weight
            if count*40 >= k*n**n:
                return x
        raise ArithmeticError('quantile')
    return quantile(1), quantile(39)


def compare(arm, jobs, other):
    vals = [j['eval'][other]['ce']-j['eval']['full']['ce'] for j in jobs]
    win, lose = sum(x > 0 for x in vals), sum(x < 0 for x in vals)
    n = win+lose
    low, high = resample_interval(vals)
    p = min(1., 2*sum(math.comb(n, k) for k in range(min(win, lose)+1))/2**n)
    leave = [mean(vals[:i]+vals[i+1:]) for i in range(len(vals))] if len(vals) > 1 else vals
    return dict(arm=arm, other=other, n=len(jobs), diff=mean(vals), median=median(vals),
                wins=win, ties=len(jobs)-n, losses=lose, q025=low, q975=high, sign_p=p,
                loo_min=min(leave), loo_max=max(leave), win_above_1em7=sum(x > 1e-7 for x in vals),
                unresolved_1em7=sum(abs(x) <= 1e-7 for x in vals), win_above_1em6=sum(x > 1e-6 for x in vals),
                fail_seeds=' '.join(str(j['seed']) for j, x in zip(jobs, vals, strict=True) if x <= 0),
                screen=('pass' if mean(vals) > 0 and win >= 7 else 'fail') if arm in 'WR' and len(jobs)==8 else 'na')


def angular(j, d):
    """Independent Haar comparison at the chosen angle when the entire sphere is feasible."""
    Q = []
    for v in (j['a'], j['t'], j['w']):
        residual = reject(unit(v), Q)
        if norm(residual) > 1e-10:
            Q.append(unit(residual))
    w = j['w']
    # Reconstruct directly from the coefficients. A degenerate perpendicular has radius zero.
    perp = reject(w, Q[:2]) if len(Q) == 3 else [0.]*len(w)
    center = add(w, perp, math.cos(j['alpha'])-1)
    diag = [max(0., 1-math.fsum(q[i]*q[i] for q in Q)) for i in range(len(w))]
    margin = min(m-d['r']*math.sqrt(p) for m, p in zip(center, diag, strict=True))
    size = math.sqrt(j['c2']+dot(w, w)+2*dot(w, j['t']))
    valid = len(Q)==3 and d['best_B'] > 0 and margin >= 0
    a = dict(dim=len(w)-len(Q), margin=margin if len(Q)==3 else None, sphere=int(valid),
             shift_rate=math.dist(j['x']['full'],w)/size, step=size)
    for name in DECISIONS:
        ok = valid and j['x'][name] != w
        u = min(1., max(-1., d['cos_B_'+name]))
        # I_((1+u)/2)(5,5) evaluated as the binomial tail for 9 trials.
        p = (1+u)/2
        a['percentile_'+name] = (math.fsum(math.comb(9, k)*p**k*(1-p)**(9-k)
                                            for k in range(5, 10)) if ok else None)
    return a


def row(j):
    d = audit(j)
    sec = j['seconds']
    out = dict(arm=j['arm'], seed=j['seed'], backend=j.get('backend','cpu'), alpha=j['alpha'],
               time_batches=j['time_batches'], replay=j['max_replay'], **d, **angular(j,d))
    out.update({f'sec_{k}':v for k, v in sec.items()})
    out['cost_pool'] = sec['full']/sec['pool']
    out['cost_now'] = sec['full']/sec['now']
    out['time_ratio'] = sec['time']/sec['full']
    base = j['eval']['base']
    for name in ('full',)+OTHERS:
        ev = j['eval'][name]
        out['ce_'+name], out['acc_'+name], out['ce33_'+name] = ev['ce'], ev['acc'], ev['ce33']
        out['diff_'+name] = ev['ce']-j['eval']['full']['ce']
        out['early_gain_'+name] = base['ce33']-ev['ce33']
        if name in DECISIONS and name != 'full':
            # Direct coordinates include any unequal recentering from zero actions.
            dx = add(j['x'][name], j['x']['full'], -1)
            via = dot(j['oracle'], dx)
            model = dot(j['b']['full'], dx)
            active = j['x'][name] != j['w'] and j['x']['full'] != j['w']
            out['virtual_'+name] = model
            out['transfer_'+name] = via-model
            out['real_distance_'+name] = norm(dx)
            out['active_'+name] = int(active)
            rho = max(-1., min(1., d['cos_full_'+name]))
            out['linear_'+name] = via
            out['finite_resid_'+name] = out['diff_'+name]-via
            out['robust_'+name] = math.sqrt((1-rho)/2) if active and rho<1 else None
            out['turn_new_'+name] = d['pred_B_full']-rho*d['pred_B_'+name] if active else None
            out['turn_cost_'+name] = (1-rho)*d['pred_B_'+name] if active else None
            if active:
                assert abs(out['turn_new_'+name]-out['turn_cost_'+name]-via) < 1e-12
                assert abs(model-d['virtual_gap_'+name]) < 1e-12
    for k in CELLS:
        out['net_'+k] = j['cross'][k]['base']-j['cross'][k]['full']
        assert abs(out['net_'+k]-d['T_'+k]+d['C_'+k]) < 1e-12
    for kind in ('T', 'net'):
        va, vb, ra, rb = (out[kind+'_'+k] for k in CELLS)
        out[kind+'_probe_drop'] = (va-vb+ra-rb)/2
        out[kind+'_path_drop'] = (va-ra+vb-rb)/2
        out[kind+'_interaction'] = va-vb-ra+rb
        assert abs(out[kind+'_probe_drop']+out[kind+'_path_drop']-va+rb) < 1e-12
    assert abs(out['net_RB']-out['diff_base']) < 1e-12
    assert abs(out['T_full']-out['C_full']-out['T_pool']+out['C_pool']-out['diff_pool']) < 1e-12
    out['joint'] = int(all(out['diff_'+k] > 0 for k in PRIMARY))
    return out


def load_panel(data, partial=False):
    jobs, hashes, identities = [], [], {}
    for arm, seed in PANEL:
        path = data/f'choose-{arm}-{seed}.json'
        if partial and not path.is_file():
            continue
        raw = path.read_bytes()
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            if not partial:
                raise
            print('Skipped incomplete JSON', path.name, file=sys.stderr)
            continue
        if partial and 'total' not in d['seconds']:
            continue
        require(d['seed']==seed and d['arm']==arm and d['n']==5362762, 'wrong seed/arm/model')
        require(len(d['w']) == 14 and len(d['eval']) == 10, 'wrong panel size')
        require(type(d['time_batches']) is int and 17 <= d['time_batches'] <= 172 and
                0 <= d['max_replay'] < 1e-4, 'budget or replay error')
        require(all('offset_err' in v and len(v['parts'])==5 for v in d['eval'].values()), 'missing diagnostics')
        times = d['seconds']
        require(set(times)=={'full','virtual','reverse','external_only','now','pool','time','total'}
                and math.isclose(times['virtual']+times['reverse'],times['full'],rel_tol=1e-10)
                and times['now'] <= times['pool'] <= times['time'] <= times['total'], 'timing mismatch')
        require(set(d['cross']) == set(CELLS) and all(len(d['cross'][k]) == 3 for k in CELLS), 'missing cross')
        require(all(v > 0 and math.isfinite(v) for v in d['seconds'].values()), 'invalid time')
        ident = d['init'], d['order']
        require(identities.setdefault(seed, ident) == ident, 'non-paired initialization or data')
        hashes.append(dict(arm=arm, seed=seed, file=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                           init=d['init'], order=d['order'], torch=d['torch'], backend=d.get('backend','cpu')))
        jobs.append(d)
    require(jobs and len({(h['backend'],h['torch']) for h in hashes}) == 1, 'mixed or empty results')
    require(all(len({v[i] for v in identities.values()}) == len(identities) for i in [0,1]), 'duplicate seed')
    return jobs, hashes


def process(data, outdir, partial=False):
    jobs, hashes = load_panel(data, partial)
    results = [row(j) for j in jobs]
    comparisons, methods = [], []
    outdir.mkdir(exist_ok=True, parents=True)
    dump(outdir/'sources.csv', hashes)
    dump(outdir/'seeds.csv', results)
    md = ['# 第三阶段配对数据表', '', f"平台 {hashes[0]['backend']}，PyTorch {hashes[0]['torch']}，共 {len(jobs)} 个起点与优化器组合。"
          '表内交叉熵差值按百万分之一为单位。配对差为对照损失减完整法损失，正值有利于完整法。各方法相对原步改善为原步损失减该法损失。原始值见 CSV。', '',
          '每个配对单位是一套初始化和训练排列。两侧符号检验剔除平局。区间为配对均值的自助百分位区间，按种子重采样，'
          '枚举所有频数向量并按多项式概率加权，取 2.5% 与 97.5% 分位。样本少且有多重比较，区间和检验只作描述。'
          '最后一列列出完整方法未严格取胜的种子。P 只作参照。', '']
    for arm, name in UNITS.items():
        js = [j for j in jobs if j['arm']==arm]
        group = [r for r in results if r['arm']==arm]
        if not js:
            continue
        def get(k):
            return [r[k] for r in group]
        def avg(k):
            return mean(get(k))
        def mic(k):
            return avg(k)*1e6
        n = len(js)
        comps = [compare(arm, js, k) for k in OTHERS]
        comparisons.extend(comps)
        passing = [c for c in comps if c['other'] in PRIMARY and c['screen']=='pass']
        print(arm, 'jobs', n, 'screens', len(passing), 'joint', sum(get('joint')), 'of', n)
        md += [f'## {name}（{n} 个起点）', '',
               f"相对全部六个主要对照同时严格胜出的起点数为 {sum(get('joint'))}/{n}。"
               +(f"通过均值与胜数筛查的对照有 {len(passing)}/6 个。" if n==8 else ''), '',
               '|对照|均值差|中位差|严格胜出|95% 配对区间|双侧 p|未胜种子|',
               '|---|---:|---:|---:|---:|---:|---|']
        for c in comps:
            band = f"[{1e6*c['q025']:.4f}, {1e6*c['q975']:.4f}]" if n==8 else '—'
            md.append(f"|{LABEL[c['other']]}|{1e6*c['diff']:+.4f}|{1e6*c['median']:+.4f}|"
                      f"{c['wins']}/{n}|{band}|{c['sign_p']:.4g}|{c['fail_seeds'] or '—'}|")
        md += ['', '### 各方法的绝对读数', '',
               '|方法|第 33 步交叉熵|第 48 步交叉熵|第 48 步准确率|相对原步改善|',
               '|---|---:|---:|---:|---:|']
        for k in ('base', 'full')+OTHERS[1:]:
            met = dict(arm=arm, method=k, n=n, ce33=avg('ce33_'+k), ce=avg('ce_'+k), acc=avg('acc_'+k),
                       gain=mean(r['ce_base']-r['ce_'+k] for r in group),
                       beat_base=sum(r['ce_base']>r['ce_'+k] for r in group))
            methods.append(met)
            md.append(f"|{LABEL[k]}|{met['ce33']:.9f}|{met['ce']:.9f}|{100*met['acc']:.3f}%|{met['gain']*1e6:+.4f}|")
        md += ['', '### 正负干预的交叉验证', '',
               'V 和 R 分别代表虚拟与真实后续训练，A 和 B 分别代表选向与评价样本。T 是正负分支的半差，C 是两分支平均损失相对原步的增量。', '',
               '|组合|T|C|净收益 T−C|正向优于反向|正向优于原步|',
               '|---|---:|---:|---:|---:|---:|']
        for k in CELLS:
            md.append(f"|{k}|{mic('T_'+k):+.4f}|{mic('C_'+k):+.4f}|{mic('net_'+k):+.4f}|"
                      f"{sum(z>0 for z in get('T_'+k))}/{n}|{sum(z>0 for z in get('net_'+k))}/{n}|")
        md += ['', f"平均奇部由 VA 到 RB 的变化中，更换样本的对称差为 {mic('T_probe_drop'):+.4f}，"
               f"更换后缀为 {mic('T_path_drop'):+.4f}，交叉差为 {mic('T_interaction'):+.4f}。"
               '前两项相加等于 VA 减 RB，交叉差单列。', '',
               '### 后验方向诊断', '',
               '在 14 维块系数空间中，向量投影到当前批梯度、衰减投影及原块长度所张成空间的正交补。真实后缀 B 的伴随只供核验，所有分支在看到 B 前已经锁定。', '',
               '|方法|与完整法平均余弦|与真实导数平均余弦|真实一阶奇部|完整相对该法一阶优势|实测优势|',
               '|---|---:|---:|---:|---:|---:|']
        for k in DECISIONS:
            md.append(f"|{LABEL[k]}|{avg('cos_full_'+k):.6f}|{avg('cos_B_'+k):.6f}|{mic('pred_B_'+k):+.4f}|"
                      f"{mic('linear_'+k) if k!='full' else 0.:+.4f}|{mic('diff_'+k):+.4f}|")
        md += ['', f"完整法在 VA 的平均一阶预测为 {mic('best_full'):.4f}，"
               f"VA 有限幅值奇部的平均绝对误差为 {1e6*mean(map(abs,get('error_A_full'))):.4f}。"
               f"在 RB，用真实伴随预测有限幅值奇部的平均绝对误差为 {1e6*mean(map(abs,get('error_B_full'))):.4f}。", '',
               '### 完整法相对各对照的优势从哪里来', '',
               '|对照|VA 一阶优势|换到 RB 的增减|有限幅值及数值余项|实测总差|',
               '|---|---:|---:|---:|---:|']
        for k in ('now', 'pool', 'time', 'end', 'external', 'random'):
            md.append(f"|{LABEL[k]}|{mic('virtual_'+k):+.4f}|{mic('transfer_'+k):+.4f}|"
                      f"{mic('finite_resid_'+k):+.4f}|{mic('diff_'+k):+.4f}|")
        if all(get('sphere')) and all(get('active_'+k).count(1)==n for k in ('pool','time')):
            md += ['', f"在全部 {n} 个起点，锁定角度后整个 11 维切空间的单位球面均可行。"
                   f"按真实一阶响应，完整法、静态同样本、静态等时方向的平均几何百分位分别为 "
                   f"{100*avg('percentile_full'):.2f}%、{100*avg('percentile_pool'):.2f}%、"
                   f"{100*avg('percentile_time'):.2f}%。该量针对另抽的球面均匀方向，不能解释为检验 p 值。"]
        md += ['', '### 成本与数值核验', '',
               f"完整干预与原步之间的距离占原步长的中位数为 {100*median(get('shift_rate')):.2f}%。"
               f"完整法与对照中任一退化的起点数为 {sum(any(not r['active_'+k] for k in DECISIONS[1:]) for r in group)}。", '',
               f"每次选择的中位耗时，完整法 {median(get('sec_full')):.2f} 秒，"
               f"静态 A {median(get('sec_now')):.2f} 秒，静态同样本 {median(get('sec_pool')):.2f} 秒。"
               f"逐起点计算的耗时倍数中位数为 {median(get('cost_now')):.2f} 与 {median(get('cost_pool')):.2f}。"
               f"静态等时使用 {min(get('time_batches'))}–{max(get('time_batches'))} 批，"
               f"计入的预算比例为 {min(get('time_ratio')):.3f}–{max(get('time_ratio')):.3f}。", '',
               f"公共角范围 {min(get('alpha')):g}–{max(get('alpha')):g} 弧度。"
               f"系数空间最大归一化误差 {max(get('geom')):.2e}，FP32 写回后的总长度最大相对误差 {max(get('actual_norm')):.2e}，"
               f"当前斜率最大归一化误差 {max(get('actual_slope')):.2e}。"
               f"重算梯度相对误差最大值为 {max(get('replay')):.2e}。", '']
    dump(outdir/'methods.csv', methods)
    dump(outdir/'paired.csv', comparisons)
    (outdir/'TABLES.md').write_text('\n'.join(md), encoding='utf8', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--partial', action='store_true', help='diagnostics only, never combine backends')
    args = p.parse_args()
    process(args.data, args.out, args.partial)
