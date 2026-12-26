"""Secondary robustness checks. No reselection or reclassification of the primary screen."""
from phase3.report import PRIMARY, LABEL, UNITS, mean, dump
from phase3.audit import require


def inspect(jobs, folder):
    raw, summary = [], []
    for job in jobs:
        ev = job['eval']
        for k in PRIMARY+('external',):
            delta = [x-y for x,y in zip(ev[k]['parts'], ev['full']['parts'], strict=True)]
            avg = ev[k]['ce']-ev['full']['ce']
            require(len(delta)==5 and abs(mean(delta)-avg)<2e-14,'incorrect batch differences')
            deleted = [mean(delta[:i]+delta[i+1:]) for i in range(5)]
            raw.append(dict(arm=job['arm'], seed=job['seed'], other=k, delta=avg,
                            minimum=min(deleted), maximum=max(deleted),
                            stable_win=int(min(deleted)>0), stable_loss=int(max(deleted)<0),
                            batch_wins=sum(x>0 for x in delta),
                            **{f'batch_{i+1}':x for i,x in enumerate(delta)}))
    for arm in UNITS:
        for k in PRIMARY+('external',):
            group=[z for z in raw if z['arm']==arm and z['other']==k]
            if not group:
                continue
            w,l=(sum(z[a] for z in group) for a in ('stable_win','stable_loss'))
            summary.append(dict(arm=arm, other=k, n=len(group), all5win=w, all5lose=l,
                                unstable=len(group)-w-l, wins=sum(z['delta']>0 for z in group),
                                avg=mean(z['delta'] for z in group), min_avg=mean(z['minimum'] for z in group),
                                max_avg=mean(z['maximum'] for z in group)))
    dump(folder/'probe_parts.csv',raw)
    dump(folder/'probe_stability.csv',summary)
    lines=['# 评价样本敏感性', '',
           '这是查看部分结果后增加的稳健性分析。主判据仍使用全部 1000 张 B 图片。每个起点的 B 分作五批，每批 200 张。'
           '从已锁定的两种读出中同时删去同一批，重新计算剩余 800 张的配对交叉熵差。'
           '五次都为正记作稳定胜，五次都为负记作稳定负，其余为不稳定。五次删除高度重叠，不能当成五个独立实验。', '',
           '差值单位为每样本百万分之一自然对数单位，正值有利于完整法。均值范围对各起点分别取最小值和最大值后再平均。'
           '该范围是逐起点删除一批所能产生的极端值，不是置信区间。', '',
           '|优化器|对照|全部图片胜数|稳定胜|稳定负|不稳定|平均差值|删批均值范围|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        lines.append(f"|{UNITS[s['arm']]}|{LABEL[s['other']]}|{s['wins']}/{s['n']}|{s['all5win']}|"
                     f"{s['all5lose']}|{s['unstable']}|{s['avg']*1e6:+.4f}|"
                     f"[{s['min_avg']*1e6:+.4f}, {s['max_avg']*1e6:+.4f}]|")
    (folder/'SENSITIVITY.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
