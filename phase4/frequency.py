"""Secondary success-frequency diagnostics, separate from the main screening rule."""
import itertools
import math
from phase4.audit import dump, require

FAMILY=16
ALPHA=.05
P0=.875
KEYS=('Z','J','agree','diff_full_base','diff_full_ref','diff_full_pool','diff_full_all','diff_full_end')


def probabilities(wins,n=8):
    require(0<=wins<=n and n==8,'need all eight seeds')
    d=n-wins
    factor=math.comb(n,d)
    a=min(1.,factor*(1-P0)**d)
    upp=1-(ALPHA/(FAMILY*factor))**(1/d) if d else 1.
    exact=sum(math.comb(n,h)*P0**h*(1-P0)**(n-h) for h in range(wins+1))
    return dict(wins=wins,tail_iid=exact,tail_bound=a,
                tail_bound_16=min(1.,FAMILY*a),upper_16=upp,excludes=int(upp<P0))


def sign_skill(g):
    matches=sum(x['J12']*x['J34']>0 for x in g)
    valid=[x for x in g if x['J12']*x['J34']!=0.]
    positives=set(i for i,x in enumerate(valid) if x['J12']>0)
    p=sum(x['J34']>0 for x in g)
    n=sum(x['J34']<0 for x in g)
    m=len(valid)
    candidates=list(itertools.combinations(range(m),sum(x['J34']>0 for x in valid)))
    right=sum(m-len(positives.symmetric_difference(idx))>=matches for idx in candidates)
    return dict(n=len(g),matches=matches,pp=sum(x['J12']>0 for x in g),
                positive=p,negative=n,best_constant=max(n,p),valid=m,shuffle_tail=right/len(candidates))


def process(rows,out):
    rates,skills=[],[]
    for arm in 'WR':
        g=[x for x in rows if x['arm']==arm]
        if len(g)<8:
            continue
        require(len(g)==8,'arm size')
        for k in KEYS:
            n=sum(x[k]>0 for x in g)
            rates.append(dict(arm=arm,item=k,**probabilities(n)))
        skills.append(dict(arm=arm,**sign_skill(g)))
    if len(rates)!=16:
        return [],[]
    dump(out/'rates.csv',rates)
    dump(out/'skill.csv',skills)
    lines=['# 工程门槛的补充敏感性分析','',
           '只计算完整面板。见[假设、推导及局限](../RISK.md)。各项统计针对四抽协议的一次完整重复。'
           '严格胜数不包括平局。保守同时上限允许八个起点重抽概率不同，假设跨起点独立，同时覆盖 16 项。'
           '标记低于 7/8 只涉及事件频率，不约束平均损失改善。此分析在看到首批记录后追加。','',
           '|组别|事件|严格胜数|同时上限|上限低于 7/8|','|---|---|---:|---:|---:|']
    for z in rates:
        name=z['item'].replace('diff_full_','完整胜 ')
        flag='是' if z['excludes'] else '否'
        lines.append(f"|{z['arm']}|{name}|{z['wins']}/8|{z['upper_16']:.4f}|{flag}|")
    lines+=['','## 局部贡献符号','',
            '前两次预演的符号用于预测另两次。恒正属于原方案。恒负和置换尾概率是额外参照，'
            '置换计算需要在零假设下种子标签可交换。','',
            '|组别|预测为正|命中|恒正命中|恒负命中|置换尾概率|','|---|---:|---:|---:|---:|---:|']
    for z in skills:
        lines.append(f"|{z['arm']}|{z['pp']}/8|{z['matches']}/8|{z['positive']}/8|"
                     f"{z['negative']}/8|{z['shuffle_tail']:.4g}|")
    (out/'rates.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    return rates,skills


def tests():
    vals=[probabilities(k) for k in range(9)]
    require([x['excludes'] for x in vals]==[1]*4+[0]*5,'simultaneous interpretation')
    require(all(x['tail_iid']<=x['tail_bound'] for x in vals),'binomial check')
    require(abs(vals[3]['upper_16']-.85896)<.0001,'upper inversion')
    x=sign_skill([{'J12':k,'J34':k} for k in [-1,1]*4])
    require(x['matches']==8 and x['shuffle_tail']==1/70,'shuffle')
    x=sign_skill([{'J12':0.,'J34':-1.} for _ in range(8)])
    require(x['matches']==0 and x['negative']==8 and x['shuffle_tail']==1.,'ties')
