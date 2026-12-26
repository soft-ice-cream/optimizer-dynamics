"""Dissect the post hoc extra component using the identities in IDENTIFY section 4.3."""
from statistics import mean
import math
from phase4 import identity as fn
from phase4.audit import close, dump, require, average


def process(jobs,totals,out):
    if len(jobs)!=16:
        return []
    records=[]
    seeds=[]
    for key in fn.PANEL:
        p=jobs[key]
        b,r,ds=p['b'],p['r'],p['draws']
        n=math.hypot(*b)
        s=fn.unit(b,None)
        here=[]
        for i,j in fn.PAIRS:
            k,l=[t for t in range(4) if t not in (i,j)]
            F=average(ds[i]['q'],ds[j]['q'])
            T=average(ds[k]['q'],ds[l]['q'])
            span=fn.extend([s],*(ds[t][name] for t in (i,j) for name in ('a','h','e')))
            w=fn.residual(F,span)
            v=fn.add(F,w,-1)
            A,B=math.hypot(*F),math.hypot(*v)
            require(min(A,B)>1.e-17,'degenerate projection')
            signed=r*fn.dot(T,w)/n
            added=r*fn.dot(T,w)/A
            cost=(1.-B/A)*r*fn.dot(T,v)/B
            actual=r*fn.dot(T,fn.add(fn.unit(F,s),fn.unit(v,s),-1.))
            require(close(added-cost,actual),'normalization identity')
            here.append(dict(arm=p['arm'],seed=p['seed'],selected=f'{i+1}{j+1}',rank=len(span),
                             J=signed,added=added,cost=cost,net=actual))
        records.extend(here)
        values={k:mean(h[k] for h in here) for k in ('J','added','cost','net')}
        for i,k in (('J','J_out2'),('net','G2_outside')):
            require(close(totals[key][k],values[i]) and close(totals[key]['first_'+k],here[0][i]),
                    'cross-validation with identity.py')
        seeds.append(dict(arm=p['arm'],seed=p['seed'],first_J=here[0]['J'],first_net=here[0]['net'],
                          signs=sum(z['J']>0 for z in here),**values))
    dump(out/'outside-detail.csv',records)
    dump(out/'outside.csv',seeds)
    lines=['# 扣除已有方向后，正的局部斜率能转化成多少收益','',
           '这个诊断在看到结果后细化，仅分解同一组一阶导数。记两条预演的完整均值为 F，'
           '在预留静态、两条起点读出、两条合并样本静态以及两条终点方向张成的空间中投影为 v，'
           '其余部分为 w。T 是另两条评价导数的均值。详细推导见[方向分解第 4.3 节](../IDENTIFY.md)。','',
           '局部斜率按固定参考梯度长度归一。加入完整空间外分量时，实际要按 F 的长度归一，'
           '同时减去原有分量缩短带来的有符号代价。以下为两次预演与两次评价轮换角色的平均。'
           '原划分始终指第 1、2 条选向，第 3、4 条评价。单位为每图 10⁻⁶ nats。','',
           r'$$',r'J_{\rm out,2}=\frac{rT^\top w}{\|b\|},\qquad '
           r'G_{\rm out,2}=\frac{rT^\top w}{\|F\|}-\left(1-\frac{\|v\|}{\|F\|}\right)\frac{rT^\top v}{\|v\|}.',r'$$','',
           '|优化器|原划分正斜率|各起点平均后为正|六划分都为正|平均斜率|新增项|归一化代价|净变化|原划分净变化|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in 'WR':
        g=[x for x in seeds if x['arm']==arm]
        counts=[sum(z['first_J']>0 for z in g),sum(z['J']>0 for z in g),sum(z['signs']==6 for z in g)]
        vals=[mean(x[k] for x in g)*1e6 for k in ('J','added','cost','net','first_net')]
        lines.append('|'+'|'.join([arm]+[f'{k}/8' for k in counts]+[f'{v:+.4f}' for v in vals])+'|')
    lines+=['','三种计数回答不同的问题。轮换消除了划分的选择波动，仍只有八个初始化。'
            '六个有序划分不独立。净变化计入方向归一化，但仍按一阶梯度评分。'
            '空间内的投影依赖完整反传结果，没有单独执行训练，不能把它解释为廉价基线。'
            '相关数据见[每起点](outside.csv)与[每个分组](outside-detail.csv)。','',
            '一个零均值反例说明为什么小样本连续为正也不能证明期望为正。令静态参考 s 与 z 正交且均为单位向量，'
            '固定半径和静态梯度长度均为 1。每次所有对照向量都沿 s，完整导数等于 s 加上随机倍数的 z。'
            '该倍数以 0.95 的概率为 1，以 0.05 的概率为 −19。其期望为零，所以独立评价下新增分量的平均斜率为零。'
            '但八个起点的 32 次重抽全部为 1 的概率约为 19.4%，这时所有分组的斜率都为正。']
    (out/'outside.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    return seeds
