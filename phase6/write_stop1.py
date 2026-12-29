"""Readable report generated only after the 16-trajectory audit."""
import statistics as st
from itertools import product
from .runner import OUT,GROUPS,COLD,WARM,RAD,PROTO,METHODS,CHECKS
from .scoring import endpoint

def report(runs,manifest,metrics,ctrl,pairs,tests,protected,history):
    lines=[]
    put=lines.append
    rates=(.001,.003)
    seeds=(7501,7502)
    names={COLD:'Cold',WARM:'Warm225',RAD:'RAdam',PROTO:'SC 原型'}
    def mean(l,m,t,metric='acc_pct'):
        xs=[v[metric] for v in metrics if v['lr']==l and v['method']==m and v['step']==t and v['seed']=='mean']
        return xs[0] if xs else None
    def milestone(l,m,t):
        ce=mean(l,m,t,'ce')
        return '缺测' if ce is None else f"{ce:.4f} / {mean(l,m,t):.2f}"
    def pct(x):
        return '无测量' if x=='' else f'{100*x:.1f}%'
    def pair(l,m):
        return [p for p in pairs if p['lr']==l and p['baseline']==m]
    def values(l,m,s):
        return {a['step']:a['acc']*100 for a in runs[s,l,m]['val']}
    def band(x):
        return f'{min(x):.4g}–{max(x):.4g}'
    put('# 第六阶段 v3 · 停靠点 1 实验核验')
    put('**已停训。** 仅使用 7501、7502 × 0.001、0.003 × 4 种方法。未执行后续网格、状态替换、冲击、冻结或盲测。原型参数固定为 ν* = 0.30、r* = 0.006、λ_step = 0.05、u_min = 0.0001。')
    put(f"共 {len(runs)} 条记录，{sum(not x['diverged'] for x in manifest)} 条未发散，{sum(x['steps'] for x in manifest):,} 步，{sum(x['probes'] for x in manifest):,} 次同批探针，累计训练计时 {sum(x['sec'] for x in manifest)/3600:.2f} 小时。")
    put('## 1　核心判断')
    for l in rates:
        a=mean(l,PROTO,6750)
        put(f"**峰值学习率 {l:g}**　原型终点准确率 {a:.2f}%。相对 Warm225 为 {a-mean(l,WARM,6750):+.2f} 个百分点，相对 RAdam 为 {a-mean(l,RAD,6750):+.2f} 个百分点。")
        if l==.001:
            put('原型'+('达到' if a>=80 else '未达到')+'约 80% 的参考水平。'+('与 Warm225 的平均差距满足' if a>=mean(l,WARM,6750)-.5 else '与 Warm225 的平均差距未满足')+'后续盲测所用的 0.5 个百分点参考线。这里仅描述两个校准种子，不能据此宣布盲测通过。')
    put('**高学习率中程**　按第 2250 步减去第 675 步的实测变化比较。CE 下降、准确率上升表示该窗口仍有学习进展。')
    put('|方法|7501 准确率变化 pp|7502 准确率变化 pp|平均变化 pp|平均 CE 变化|')
    put('|---|---:|---:|---:|---:|')
    for m in METHODS:
        v=[values(.003,m,s) for s in seeds]
        if any(675 not in a or 2250 not in a for a in v): continue
        d=[a[2250]-a[675] for a in v]
        dc=mean(.003,m,2250,'ce')-mean(.003,m,675,'ce')
        put(f'|{names[m]}|{d[0]:+.2f}|{d[1]:+.2f}|{st.mean(d):+.2f}|{dc:+.4f}|')
    put('两个种子无法检验常用 5% 显著性水平。即使两次均赢，单侧配对符号检验最小 p 值也为 0.25。基线若没有复现旧停滞，不能将原型的进展直接归为“消除停滞”。')
    put('## 2　固定验证集与终点配对')
    put('每格给出无平滑验证交叉熵（nats/图）和 Top-1（%），两种子等权平均。原始逐种子记录见 [milestones.csv](milestones.csv)。如有发散，终点按 max(log 10, 最后有限 CE) 与 10% 计分，缺失的中途读数不插补。')
    for steps in (CHECKS[:4],CHECKS[4:]):
        put('|学习率|方法|'+'|'.join(str(t) for t in steps)+'|')
        put('|---:|---|'+'---:|'*len(steps))
        for l,m in product(rates,METHODS):
            put(f'|{l}|{names[m]}|'+'|'.join(milestone(l,m,t) for t in steps)+'|')
        put('')
    put('终点差值均为原型减去对照。正的准确率差和负的 CE 差有利于原型。')
    put('|学习率|对照|7501 Δpp|7502 Δpp|平均 ΔCE|原型 CE 胜数|')
    put('|---:|---|---:|---:|---:|---:|')
    for l,m in product(rates,METHODS[:3]):
        p=pair(l,m)
        put(f"|{l}|{names[m]}|{p[0]['delta_acc_pp']:+.2f}|{p[1]['delta_acc_pp']:+.2f}|{st.mean(x['delta_ce'] for x in p):+.5f}|{sum(x['win_ce'] for x in p)}/2|")
    put('## 3　实际增益与探针覆盖')
    put('在增益小于 1 的步上，按较小的限值把制动归入信任域或曲率。占比分母为对应窗口的所有步。用同批前向计算实际位移的一阶项与余项。K 的上升采用半权更新，释放按相邻探针的实际步数间距计算。')
    put('|种子|学习率|总探针|末次步号|启动平均 u|676–2250 平均 u|中程信任域占比|中程曲率占比|2251 后平均 u|')
    put('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for row in manifest:
        if row['method']!=PROTO: continue
        s,l=row['seed'],row['lr']
        a={x['period']:x for x in ctrl if (x['seed'],x['lr'],x['method'])==(s,l,PROTO)}
        if not all(k in a for k in ('startup','plateau','tail')): continue
        b=a['plateau']
        put(f"|{s}|{l}|{row['probes']}|{row['last_probe']}|{a['startup']['avg_gain']:.4f}|{b['avg_gain']:.4f}|{pct(b['trust_fraction'])}|{pct(b['curv_fraction'])}|{a['tail']['avg_gain']:.4f}|")
    put('各臂使用同一探针触发规则，基线只做诊断。触发时点依赖状态，无法用所有触发点的高失真频率直接估计全时段概率。下表只比较四臂均测得的同一启动或心跳时点，排除额外触发的选择差异。')
    put('|种子|学习率|共同点数|最后共同步号|Cold 超阈率|Warm 超阈率|RAdam 超阈率|原型超阈率|')
    put('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for s,l in product(seeds,rates):
        curves=[{x['step']:x['probe']['nu_tilde'] for x in runs[s,l,m]['trajectory'] if x['probe'] and (x['step']<=32 or (x['step']-32)%20==0)} for m in METHODS]
        common=set.intersection(*(set(x) for x in curves))
        vals=[pct(sum(x[t]>.5 for t in common)/len(common)) for x in curves] if common else ['缺测']*4
        put(f'|{s}|{l}|{len(common)}|{max(common,default=0)}|'+'|'.join(vals)+'|')
    put('超阈率指 ν̃ > 0.5 的比例。500 次上限用尽后，控制器保持上一次曲率包络，仍逐步更新信任域。RAdam 首五步无整流增益，后续随机项按 r_t 缩放，解耦衰减仍用基础学习率。其 K 为诊断量。所有基线均开探针，因此本段不评判部署计时门槛。')
    put('## 4　十项实现复核')
    t=tests['passed']
    first=[z['trajectory'][0] for k,z in runs.items() if k[1]==.003 and z['trajectory']]
    put('|项|核验依据|')
    put('|---|---|')
    checks=[
       '每轮一次全排列，225 批共 45,000 个不同索引。逐轮检查覆盖并比对同种子的索引和增强生成器状态哈希。',
       '单微批 CUDA Graph 重放 8 次，梯度累积，微批 25，两个 TF32 开关均关。真实 ViT 冷启动与固定单位增益闭环 30 步的参数和两矩最大差均为 0。',
       '验证 5,000 图按 25 图切分，先把 logits 转 FP64，再计算无平滑 CE 与分类正确数。',
       '调用 train.rate(t−1, False) 缩放峰值，按原阶段已完成步号对齐。逐步复核零下限余弦尾，末次更新并不强行取零。',
       f"先对旧参数衰减。真实更新函数与官方 AdamW 的 10 步最大误差 {max(t['official'][COLD]):.3g}。",
       f"RAdam 第 5 步仍走未整流分支，第 6 步切换。与官方 10 步最大误差 {max(t['official'][RAD]):.3g}。按 v3 使用偏差校正后分母加 ε，官方当前版本的 ε 位置略有差别，测试为容差对齐。",
       '真实模型按父模块识别全部 25 个 LayerNorm。5 个互斥组覆盖 '+str(sum(t['grouping']['sizes']))+' 个坐标，逐参数核对 phase1 的衰减系数。',
       f"先组内归约再求范数比，χ 按坐标平均。0.003 首步 norm_head 为 {band([x['r_raw']['norm_head'] for x in first])}，embed_tokens 为 {band([x['r_raw']['embed_tokens'] for x in first])}。",
       '以当步预条件器作用于上一步动量和当步梯度。首步五组 c 均为 0，第二步用独立双精度内积复算。',
       f"缓存增强后微批，FP64 记录同批损失、ΔL1、R2、B1、E1、ν̃。正交测试 E1={t['taylor']['orthogonal']['E1']:.6g}，ν̃={t['taylor']['orthogonal']['nu_tilde']:.5g}。逐探针核算分母、触发、K 与反馈更新。"]
    for i,item in enumerate(checks,1): put(f'|{i}|{item}|')
    put(f"完整性检查覆盖 {protected} 份受保护文件。phase5.verify --check 运行后输出为 {history}。旧探索记录按原清单隔离。两种子与两学习率下 Cold、Warm 第 32 步状态保存在 phase6/states32，未进行状态替换。")
    put('以上检查结合源码、硬断言及落盘量复核。仅凭摘要不能重建每一步全量梯度，也没有独立重训。对恒曲率二次函数的不动点测试无法证明真实网络的全局稳定性。尚无静态护栏消融，不能将性能差异单独归因于有效曲率反馈。')
    put('## 5　复查入口')
    put('[六项测试](tests.json) · [轨迹哈希及运行时间](manifest.csv) · [里程碑](milestones.csv) · [终点](endpoints.csv) · [配对差](paired.csv) · [分组与全局状态分布](state_distributions.csv) · [控制分解](control.csv) · [逐次探针](probes.csv)')
    put('统计表覆盖全程、1–225、226–2250、676–2250 和 2251–6750，分别记为 full、startup、middle、plateau、tail。分组状态使用每一步，探针项只统计实际测量点。重建表格使用 python -B -m phase6.report_clean16，不会触发训练。')
    text=''
    for line in lines:
        if text and not (line.startswith('|') and text.rstrip().endswith('|')): text+='\n'
        text+=line+'\n'
    (OUT/'REPORT.md').write_text(text,encoding='utf8')

