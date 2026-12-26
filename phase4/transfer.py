"""Exploratory, exact self-evaluation vs transfer decompositions. No new training."""
from statistics import mean
import math
from phase3.audit import add, unit, norm, dot, require, reject
from phase4.audit import average, dump, close, summary_job

SPLITS=(((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2)))
BASES=('ref','pool','all','end')


def decide(b,draws):
    Q,E,H=[average(*(d[k] for d in draws)) for k in ('q','e','h')]
    directions={'ref':unit(b),'pool':unit(H),'all':unit(average(b,H,H)),
                'end':unit(E),'full':unit(Q)}
    require(all(norm(v)>.999999 for v in directions.values()),'undefined direction')
    return Q,directions


def symmetric(b,ds,r,split):
    (A,left),(B,right)=[decide(b,[ds[i] for i in side]) for side in split]
    diff=add(A,B,-1)
    penalties={k:r*dot(diff,add(left[k],right[k],-1))/2 for k in left}
    factor=r*(norm(A)+norm(B))/2
    cosine=dot(left['full'],right['full'])
    require(close(penalties['full'],factor*(1-cosine)),'angular identity')
    out=dict(turn=penalties['full'],cos=cosine,weighted_norm=factor)
    for k in BASES:
        va=add(left['full'],left[k],-1)
        vb=add(right['full'],right[k],-1)
        origin=r*(dot(A,va)+dot(B,vb))/2
        transfer=r*(dot(B,va)+dot(A,vb))/2
        penalty=penalties['full']-penalties[k]
        require(origin>=-1e-14 and close(origin-transfer,penalty),'transfer decomposition')
        out.update({'self_'+k:origin,'gain_'+k:transfer,'discount_'+k:penalty,
                    'baseline_discount_'+k:penalties[k],
                    'cos_'+k:dot(left[k],right[k]),'forward_'+k:r*dot(B,va),
                    'reverse_'+k:r*dot(A,vb)})
    require(out['turn']>=-1e-14 and close(out['turn'],out['discount_ref']),'fixed direction')
    return out


def per_seed(j):
    b,r,ds=j['b'],j['r'],j['draws']
    tag=dict(arm=j['arm'],seed=j['seed'])
    rows=[dict(**tag,split=''.join(str(i+1) for i in halves[0]),
               **symmetric(b,ds,r,halves)) for halves in SPLITS]
    row=dict(**tag,**{k:mean(v[k] for v in rows) for k in rows[0] if k not in (*tag,'split')})
    audit=summary_job(j)
    for k in BASES:
        require(close(rows[0]['forward_'+k],audit['linear_full_'+k]),'locked half')
    q=[z['q'] for z in ds]
    s=unit(b)
    upper=lambda y:r*(norm(y)-dot(s,y))
    row.update(U1=mean(upper(x) for x in q),U2=row['self_ref'],U4=upper(average(*q)))
    # Convexity holds exactly for U4 <= U2 <= U1.
    require(row['U1']+1.e-13>=row['U2'] and row['U2']+1.e-13>=row['U4'],'nested means')
    require(.5*(row['gain_ref']+row['U2'])<=row['U4']+1.e-13, 'directional sandwich')
    row['common_gap']=row['U4']-row['gain_ref']
    require(row['common_gap']>=-1.e-13,'nonnegative realized gap')
    # Independent reconstruction of the leave-pair-out score of each comparator.
    for k in BASES:
        terms=[]
        for left,right in SPLITS:
            for side,test in ((left,right),(right,left)):
                _,dirs=decide(b,[ds[i] for i in side])
                terms.append(dot(average(*(q[i] for i in test)),dirs[k]))
        value=r*(norm(average(*q))-mean(terms))
        require(close(value,row['common_gap']+row['gain_'+k]),'common oracle difference')
        row['cap_'+k]=value
    return row,rows


def process(jobs,out):
    seeds=[]
    pairs=[]
    for k,j in sorted(jobs.items(),key=lambda x:('WR'.index(x[0][0]),x[0][1])):
        row,detail=per_seed(j)
        seeds.append(row)
        pairs.extend(detail)
    dump(out/'split.csv',seeds)
    dump(out/'split-detail.csv',pairs)
    lines=['# 两条预演在同一状态重做，方向是否稳定','',
           '这是在开始观察数据后增加的线性诊断。每组四条轨迹只有三种分成两对的方法。'
           '把两对轮流作为预演，比较在自己一侧评价和换到对侧评价时的优势。'
           '每个起点先平均三种划分，随后等权平均起点。三种划分并不独立。'
           '这不会改变主实验中预演 1、2 向评价 3、4 转移的有限损失差。详见[恒等式](../TRANSFER.md)。','',
           '数值为每图 10⁻⁶ nats。正向迁移收益说明完整方向优于对照。自身优势减去两种方法的折损差等于迁移收益。'
           '最后两列是重复预演时两组分别算出的方向之间余弦的均值，完整法与对照各有一列。','',
           '|组别|起点数|对照|自身优势|完整折损|对照折损|迁移收益|完整余弦|对照余弦|',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for arm in 'WR':
        panel=[v for v in seeds if v['arm']==arm]
        if not panel:
            continue
        avg=lambda k:mean(x[k] for x in panel)
        for k in BASES:
            scores=[avg('self_'+k),avg('turn'),avg('baseline_discount_'+k),avg('gain_'+k)]
            lines.append('|'+ '|'.join([arm,str(len(panel)),k]+[f"{t*1e6:+.4f}" for t in scores]+
                                        [f"{avg('cos'):.4f}",f"{avg('cos_'+k):.4f}"])+'|')
    lines+=['','对 ref 的平均实现收益和条件最优收益的估计界限如下。每一列都是样本估计，'
             '表中不等式所涉及的未知条件最优收益只在重复抽样取期望后才受到约束。','',
             '|组别|跨两组实现收益|四条先看后选|两条先看后选|一条先看后选|',
             '|---|---:|---:|---:|---:|']
    for arm in 'WR':
        panel=[v for v in seeds if v['arm']==arm]
        if panel:
            lines.append('|'+arm+'|'+'|'.join(f"{mean(v[k] for v in panel)*1e6:+.4f}"
                         for k in ('gain_ref','U4','U2','U1'))+'|')
    lines+=['','## 相对于不同基准的局部余量','',
            '在相同信息与可行半径下，若真实未来独立，最优条件方向相对于各基准的期望一阶余量，'
            '不超过下列各估计量的期望。下表列样本均值，单位为 10⁻⁶ nats/图。'
            '这是事后量级检查，没有样本覆盖保证，不能当作置信上限。见[分解第 5 节](../TRANSFER.md)。','',
            '|组别|固定静态|同样本静态|合并静态|终点|与各自迁移收益的共同差距|',
            '|---|---:|---:|---:|---:|---:|']
    for arm in 'WR':
        panel=[v for v in seeds if v['arm']==arm]
        if panel:
            keys=['cap_'+k for k in BASES]+['common_gap']
            lines.append('|'+arm+'|'+'|'.join(f"{mean(v[k] for v in panel)*1e6:+.4f}" for k in keys)+'|')
    lines+=['','[逐起点](split.csv)和[三种划分](split-detail.csv)包含完整数值。']
    (out/'split.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    return seeds


def tests():
    b=[1.,0.]
    for z in (0.,.5,2.):
        # Two equiprobable load signs. Their population average is the static direction.
        ds=[dict(q=[1.,x],e=b,a=b,h=b) for x in (z,z,-z,-z)]
        m=symmetric(b,ds,1,SPLITS[0])
        require(m['self_ref']>=0. and m['gain_ref']<=1e-14 and
                close(m['turn'],2*z*z/math.hypot(1,z)), 'mirror')
        ds=[dict(q=[1.,z],e=b,a=b,h=b)]*4
        d=symmetric(b,ds,1,SPLITS[0])
        require(close(d['turn'],0) and close(d['gain_ref'],math.hypot(1,z)-1),'repeated')
