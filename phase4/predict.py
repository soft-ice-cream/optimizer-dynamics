"""An exploratory bound on predicting a fresh sign at the same fixed histories."""
import math
from itertools import product
from phase4 import stats
from phase4.audit import close, dump, require


def tail(x,p):
    """For 8 independent [0,1]-scores of average expectation at least p."""
    require(0<=x<=8 and 0<=p<=1,'bounded variables')
    best=1.
    for a in range(1,9):
        if a>x:
            z=math.fsum((a-j)*math.comb(8,j)*p**j*(1-p)**(8-j) for j in range(a))
            best=min(best,z/(a-x))
    return best


def upper(x):
    if x==8:
        return 1.
    if tail(x,.5)<.025:
        return None
    lo,hi=.5,1.
    for _ in range(60):
        p=(lo+hi)/2
        if tail(x,p)>.025:
            lo=p
        else:
            hi=p
    return (1+math.sqrt(2*hi-1))/2


def tests():
    require(close(tail(3,25/32),.01759055976799573),'hinge value')
    require(tail(19/6,25/32)<.025<tail(20/6,25/32),'support')
    require(abs(upper(3)-.86290052)<1.e-8 and upper(8)==1 and upper(0) is None,'inversion')
    # Positive, negative and tied targets on two independent two-draw measurements.
    for weights in ((.4,.4,.2),(.8,.2,0.),(1.,0.,0.),(0.,0.,1.)):
        s=(1,-1,0)
        x=sum(weights[i]*weights[j]*(1+s[i]*s[j])/2 for i,j in product(range(3),repeat=2))
        require(close(x,(1+(weights[0]-weights[1])**2)/2),'sign moment')
    # An asymmetric panel with non-Bernoulli X checks the complete discrete CDF.
    prob=[.05,.95,.35,.65,.8,.4,.2,.9]
    mass={}
    for seq in product((0,1),repeat=8):
        k=sum(seq)+8
        mass[k]=mass.get(k,0)+math.prod(p if x else 1-p for p,x in zip(prob,seq))
    p=(8+sum(prob))/24
    for k in mass:
        require(sum(v for h,v in mass.items() if h<=k)<=tail(k/3,p)+1.e-12,'heterogeneous tail')


def work(jobs,out):
    if len(jobs)!=16:
        return []
    rows,details=[],[]
    sign=lambda x:int(x>0)-int(x<0)
    for arm in 'WR':
        total=0
        for seed in range(6801,6809):
            j=jobs[arm,seed]
            m,pairs=stats.mechanisms(j['b'],j['draws'],j['r'])
            products=[sign(pairs[i]['J'])*sign(pairs[j]['J']) for i,j in stats.DISJOINT]
            require(products[0]==sign(m['J_split_product']),'locked signs')
            details.append(dict(arm=arm,seed=seed,s12_34=products[0],s13_24=products[1],s14_23=products[2],
                                ties=products.count(0),m2=sum(products)/3))
            total+=sum(products)
        x=(24+total)/6
        p=tail(x,25/32)
        rows.append(dict(arm=arm,sign_m2=total/24,sum_X=x,tail=p,tail_2=min(1.,2*p),
                         best_sign_upper=upper(x)))
    dump(out/'predict.csv',rows)
    dump(out/'predict-detail.csv',details)
    lines=['# 预测新一对响应的符号，理论上能达到多高命中率','',
           '这项分析在看到部分结果后提出，用于区分预报规则和评价目标本身的随机性。'
           '它考虑所有知道当前前史、允许额外独立预演、但无法看到真实未来随机流的正负预报。'
           '目标是新的两次抽样所测 J 的符号。没有回答真实条件斜率的符号，也没有为实际损失建立上界。'
           '计算见[推导](../PREDICT.md)。','',
           '|优化器|平均符号偏向平方的估计|有界分数总和|若平均命中率至少为 7/8，观测分数及以下的概率上界|两组校正后|最优命中率同时上限|',
           '|---|---:|---:|---:|---:|---:|']
    for z in rows:
        vals=[z['arm']]+['空集' if z[k] is None else f'{z[k]:.5f}' for k in
                         ('sign_m2','sum_X','tail','tail_2','best_sign_upper')]
        lines.append('|'+'|'.join(vals)+'|')
    lines+=['','校正只覆盖此固定问题下的两个优化器。其他分析不在该校正内。'
            '上限高于 7/8 时不能排除高命中率，亦不说明已经达成。'
            '负的平方估计不作截断或开方。每个起点只有一份独立实验，详见[三种划分](predict-detail.csv)。']
    (out/'predict.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    return rows
