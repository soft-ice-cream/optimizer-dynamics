"""Supplementary 2 vs 4 previews on the same, new, held-out derivatives."""
import math
from itertools import combinations, product
from statistics import mean
from phase3.audit import add, dot, norm, unit, require
from phase4 import six
from phase4.audit import close, read, dump, stamp, average

CONTROLS=('all','end','ref')


def contrasts(b,r,draws):
    """Run frozen actions on 5,6 and a separate retrospective symmetric diagnostic."""
    assert len(draws)==6
    s=unit(b)
    seq=tuple(range(6))
    pair=list(combinations(seq,2))
    four=list(combinations(seq,4))
    fallback=set()

    def directions(index):
        def get(name,head=()):
            vec=average(*head,*(draws[j][name] for j in index))
            if norm(vec)<=1.e-17:
                fallback.add((name,index))
                return s
            return unit(vec)
        return dict(full=get('q'),all=get('h',(b,)),end=get('e'),ref=s)
    dirs={k:directions(k) for k in pair+four}

    def score(j,A,m):
        return r*dot(draws[j]['q'],dirs[A][m])
    def diff(j,A,m):
        assert j not in A
        return score(j,A,'full')-score(j,A,m)
    def delta(j,F,m):
        return diff(j,F,m)-mean(diff(j,B,m) for B in combinations(F,2))

    F=four[0]
    out=[]
    for m in CONTROLS:
        two,four_score=[mean(diff(j,A,m) for j in (4,5)) for A in (pair[0],F)]
        full_inc,ctrl_inc=[mean(score(j,F,k)-score(j,pair[0],k) for j in (4,5))
                           for k in ('full',m)]
        require(close(four_score-two,full_inc-ctrl_inc),'anchor comparison')
        d5,d6=[delta(j,F,m) for j in (4,5)]
        fourth=mean(delta(j,A,m) for A in four for j in seq if j not in A)
        direct=[mean(diff(j,A,m) for A in group for j in seq if j not in A)
                for group in (pair,four)]
        require(close(fourth,direct[1]-direct[0]),'symmetric comparison')
        loo=[]
        for i in seq:
            loo.append(mean(delta(j,tuple(k for k in seq if k!=j and k!=i),m) for j in seq if j!=i))
        require(close(fourth,mean(loo)),'leave-one-out identity')
        out.append(dict(control=m,anchor_two=two,four=four_score,anchor_change=four_score-two,
                        full_change=full_inc,control_change=ctrl_inc,two_avg=four_score-(d5+d6)/2,
                        change=(d5+d6)/2,change_5=d5,change_6=d6,conditional_var=((d5-d6)/2)**2,
                        rotation=fourth,rotate_two=direct[0],rotate_four=direct[1],
                        omit_min=min(loo),omit_max=max(loo),fallback=len(fallback)))
    return out,dirs[pair[0]]


def tests():
    six.tests()
    # Averaging reduces variance but normalization can worsen direction selection.
    # P(q=1)=.8 and P(q=-3.5)=.2. Verify all 64 ordered sequences.
    values=[]
    for xs in product((1.,-3.5),repeat=6):
        p=math.prod(.8 if x>0 else .2 for x in xs)
        rows,_=contrasts([1.],1.,[dict(q=[x],h=[1.],e=[1.]) for x in xs])
        values.append((p,rows[0]))
    for metric in ('rotation','anchor_change','change'):
        require(close(sum(w*d[metric] for w,d in values),-.04608),'fixed sign counterexample')


def process(cpu,folder,out):
    sources,rows,grams=[],[],[]
    for path in sorted(folder.glob('extra-*.json')):
        ex,sha=read(path)
        k=arm,seed=ex['arm'],ex['seed']
        require(arm in ('W','R') and seed in (6807,6808) and ex['backend']=='cpu','supplement set')
        require(path.name==f'extra-{arm}-{seed}.json','supplement name')
        require('unit' not in ex and [d['i'] for d in ex['draws']]==[4,5],'new indices')
        require(ex['max_replay']<1.e-4 and ex['total']>0.,'extra replay')
        for d in ex['draws']:
            require('losses' not in d and all(len(d[v])==14 and all(map(math.isfinite,d[v]))
                                              for v in ('a','e','h','q','edecay')),'derivative only')
        j=cpu.get(k)
        keys=('arm','seed','init','order','state','b','r','alpha','backend','torch','n','w','a','t','mid')
        reason='absent' if j is None else ','.join(a for a in keys if ex[a]!=j[a])
        sources.append(dict(arm=arm,seed=seed,sha256=sha,matched=int(not reason),unmatched=reason,
                            state=ex['state'],seconds=ex['total']))
        if reason:
            continue
        all_draws=j['draws']+ex['draws']
        for key in ('ids','probe_ids','suffix_ids','crop_rng'):
            for d in all_draws:
                stamp(d[key])
            require(len({d[key] for d in all_draws})==6,'duplicate streams')
        raw,dirs=contrasts(j['b'],j['r'],all_draws)
        for m,v in dirs.items():
            require(math.dist(j['unit'][m],v)<1.e-11,'reproduced locked direction')
        rows.extend(dict(arm=arm,seed=seed,**u) for u in raw)
        grams.append(dict(arm=arm,seed=seed,**six.analyze(j['b'],j['r'],all_draws)))
    dump(out/'extra-sources.csv',sources)
    dump(out/'extra.csv',rows)
    dump(out/'gram.csv',grams)
    if not grams:
        return sources,grams
    lines=['# 从两次增加到四次预演','',
           f'可严格核对 {len(grams)}/4 组，收到 {len(sources)}/4 份额外 CPU 摘要。'
           '按[额外方案](../EXTRA.md)执行。原主筛查仅使用前四次重抽。'
           '本表的前瞻比较冻结所有候选后仅用新抽的第 5、6 条评价。它们的静态梯度和终点导数只供事后诊断使用。'
           '数值为一阶损失改善，单位为 10⁻⁶ nats/图。没有额外执行有限干预。','',
           '## 同两条新激励下的比较','',
           '正号表示完整方向优于对应对照。“原两次”用第 1、2 条预演。“两次平均”在前四条中遍历全部六个二元子集，再平均收益。'
           '“增量”是四次减两次平均。最后两列分别在第 5、6 条上计算该增量。','',
           '|优化器|起点|对照|原两次|两次平均|四次|增量|第 5 条|第 6 条|',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        a=[row['arm'],str(row['seed']),row['control']]
        a.extend(f'{row[k]*1e6:+.3f}' for k in ('anchor_two','two_avg','four','change','change_5','change_6'))
        lines.append('|'+'|'.join(a)+'|')
    lines+=['','[数值表](extra.csv)还给出对照和完整方向分别相对原两次的变化。'
            '给定前四条时，两个新评价增量的差平方除以 4 无偏估计其均值的条件方差，仅有一个自由度。'
            'rotation 为事后将六条轮换的分数，omit_min 与 omit_max 为逐次移除一条后的轮换范围。'
            '共用重抽使这些分数相关。不能据此增加起点数。','',
            '## 六条中是否有静态和终点均值都无法表示的部分','',
            '下表是[联合行列式](../SIX.md)的估计。它和绝对项均值使用同一缩放，均按原始数值列出。'
            '绝对项均值只用来看不同排列间的抵消。加权行列式不是损失改善。','',
            '|优化器|起点|联合行列式|绝对项均值|静态与终点子式|','|---|---:|---:|---:|---:|']
    for z in grams:
        lines.append(f"|{z['arm']}|{z['seed']}|{z['Gram_heq']:+.4g}|{z['Gram_heq_abs']:.4g}|{z['Gram_he']:+.4g}|")
    lines+=['','[全部子式](gram.csv) · [来源与配对](extra-sources.csv)。'
            '实际每个起点只有一个六元组。估计可为负，正值也不能确立总体方向独立。'
            f'轮换中的退化回退数按每起点累加为 {sum(z["fallback"] for z in rows if z["control"]=="all")}。']
    (out/'extra.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    return sources,grams


if __name__=='__main__':
    tests()
    print('Verified six-draw determinant and all 64 scalar redraws.')
