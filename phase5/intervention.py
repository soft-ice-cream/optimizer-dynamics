"""Summarize the separate crossed-state panel, including a motion-only control."""
import math
from statistics import mean
from pathlib import Path
import json

from .functional import csv_write, pair_mean, stats
from .statistical import measure


def inner(G, x, y):
    return math.fsum(G[i][j]*a*b for i,a in x.items() for j,b in y.items())


def plus(x,y,t=1.):
    return {i: x.get(i,0.)+t*y.get(i,0.) for i in x.keys()|y.keys()}


def contrast(o):
    a,b,c,d=o
    p=((a-c)+(b-d))/2
    q=((a-b)+(c-d))/2
    k=((a-b)-(c-d))/2
    assert abs(a-d-p-q) < 1.e-11
    return {'N':a-d,'P':p,'Q':q,'K':k}


def validate(G, t):
    n=12 if t==48 else 10
    assert len(G)==n and all(len(row)==n and all(math.isfinite(v) for v in row) for row in G)
    # Covariances may be singular, particularly when the two suffixes coincide.
    tol=1.e-10*max(1.e-20,max(G[i][i] for i in range(n)))
    a=[list(x) for x in G]
    for i in range(n):
        for j in range(n):
            assert abs(G[i][j]-G[j][i])<=tol
    # Pivoted residual (Gram-Schmidt on the small covariance).
    remaining=set(range(n))
    while remaining:
        k=max(remaining,key=lambda i:a[i][i])
        if a[k][k] <= tol:
            assert max(abs(a[i][j]) for i in remaining for j in remaining)<=4*tol
            break
        remaining.remove(k)
        for i in remaining:
            for j in remaining:
                a[i][j]-=a[i][k]*a[k][j]/a[k][k]
    if t==35:
        # Two ways of naming the one-step free history probe. The true
        # suffixes are independently drawn from the very first step.
        assert max(abs(a-b) for a,b in zip(G[1],G[3],strict=True)) <= tol


def moment(G,t):
    validate(G,t)
    def ip(x,y):
        return inner(G,x,y)
    e=[{i:1.} for i in range(len(G))]
    init,one,p0,q0,p1,q1,p2,q2,k1,k2=e[:10]
    targets={'P':(p1,p2),'Q':(q1,q2),'N':(plus(p1,q1),plus(p2,q2)),
             'K':(k1,k2),'Q_a':(plus(q1,k1),plus(q2,k2)),
             'Q_b':(plus(q1,k1,-1),plus(q2,k2,-1))}
    d={}
    for key,(x,y) in targets.items():
        d['A_'+key]=(ip(x,x)+ip(y,y))/4
        d['M_'+key]=ip(x,y)/2
        assert d['A_'+key]+1e-12 >= abs(d['M_'+key])
    for k in ('A','M'):
        d[k+'_mix']=d[k+'_N']-d[k+'_P']-d[k+'_Q']
        assert abs(d[k+'_Q']+d[k+'_K']-(d[k+'_Q_a']+d[k+'_Q_b'])/2)<1e-12
    def forecast(tag,u,target):
        x,y=targets[target]
        d['B_'+tag]=b=ip(u,u)/2
        d['C_'+tag]=c=(ip(u,x)+ip(u,y))/4
        d['H_'+tag]=h=2*c-b
        d['R_'+tag]=r=d['M_'+target]-h
        assert abs(r-ip(plus(x,u,-1),plus(y,u,-1))/2)<1.e-12
    forecast('Q',q0,'Q')
    forecast('one',one,'Q')
    forecast('N',plus(p0,q0),'N')
    forecast('init',init,'N')
    d['Q_vs_one']=d['H_Q']-d['H_one']
    d['N_vs_init']=d['H_N']-d['H_init']
    if t==48:
        pm,qm=e[10:12]
        for tag,u,v in [('Q',q0,qm),('N',plus(p0,q0),plus(pm,qm))]:
            forecast('move_'+tag,v,tag)
            diff=plus(u,v,-1.)
            d['residual_'+tag]=max(0.,ip(diff,diff)/2)
            d['cos_'+tag]=ip(u,v)/(ip(u,u)*ip(v,v))**.5 if ip(u,u)*ip(v,v)>0 else 0.
            d['gain_'+tag]=d['H_'+tag]-d['H_move_'+tag]
    return d


def per_seed(job,t):
    raw=job['parts'][str(t)]
    row=pair_mean([moment(G,t) for G in raw['gram']])
    ce=[contrast(o) for o in raw['ce']]
    pred=contrast(job['forecast'][str(t)])
    for k in ('N','P','Q','K'):
        values=[c[k] for c in ce]
        m=measure(values)
        for metric in ('A','M'):
            row['ce_'+metric+'_'+k]=m[metric]
        h=pred[k]*(mean(values)-pred[k]/2)
        row['ce_H_'+k]=h
        if t==48:
            v=contrast(job['motion'])[k]
            row['ce_gain_'+k]=h-v*(mean(values)-v/2)
    return row


def analyze(directory,out,partial=False):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for f in sorted(Path(directory).glob('state-*.json')):
        j=json.loads(f.read_bytes())
        assert not j['smoke'] and j['backend']=='cpu'
        assert f.name==f"state-{j['arm']}-{j['seed']}.json"
        assert j['arm'] in ('W','R') and 7301<=j['seed']<=7308
        assert j['forecast']['34'][::2] == j['forecast']['34'][1::2]
        for t in (35,38,48):
            rows.append(dict(arm=j['arm'],seed=j['seed'],step=t,**per_seed(j,t)))
    assert 0<len(rows)<=48 and (partial or len(rows)==48)
    keys=sorted(set().union(*(r.keys() for r in rows))-{'arm','seed','step'})
    csv_write(out/'intervention.csv',[{k:r.get(k) for k in ('arm','seed','step',*keys)} for r in rows])
    summ=[]
    for arm in 'WR':
        for t in (35,38,48):
            sub=[r for r in rows if r['step']==t and r['arm']==arm]
            if not sub: continue
            for k in keys:
                if k in sub[0]:
                    summ.append(dict(arm=arm,step=t,metric=k,**stats([r[k] for r in sub])))
    csv_write(out/'intervention-summary.csv',summ)
    table={(r['arm'],r['step'],r['metric']):r for r in summ}
    doc=['# 固定网络权重，交换完整历史状态','',
         f'独立的 GitHub 补充记录有 {len(rows)//3}/16 份。每个起点一组，自然首批两份、后续两条、读出两组。'
         '在每一条后续内部，参数相同但两矩不同的两份网络在第 35 步的梯度完全相同。两条后续从第 35 步起独立。'
         '公式与限制见[干预设计](../STATE.md)。','']
    def section(title,cols,steps=(35,38,48),counts=True):
        doc.extend(['## '+title,'','|优化器|步|'+'|'.join(cols)+'|','|---|---:|'+'---:|'*len(cols)])
        for a in 'WR':
            for t in steps:
                if (a,t,cols[0]) not in table: continue
                def item(k):
                    z=table[a,t,k]
                    num=f"{z['mean']:+.5g}" if not k.startswith('cos_') else f"{z['mean']:.10f}"
                    return num+(f" ({z['wins']}/{z['n']})" if counts else '')
                doc.append(f'|{a}|{t}|'+'|'.join(item(k) for k in cols)+'|')
        doc.append('')
    section('函数效应按图像和类平均',('A_N','M_N','M_P','M_Q','M_mix','M_K'),counts=False)
    doc.extend(['N 是两个真实状态的总差，P 和 Q 分别是对称的参数效应与两矩效应。'
                'M_mix 是交叉项，可以为负。M_K 检查两种固定权重下换矩的效果是否不同。'
                'M_Q 度量两份固定参数上先平均再比较的历史响应。括号内给出严格为正的起点数。',''])
    section('用事前固定的自由演化预测历史效应',('A_Q','M_Q','C_Q','H_Q','H_one'))
    doc.extend(['C_Q 是自由演化的历史效应与真实历史效应的有符号交叉量，H_Q 是按原幅值应用后相对零的半平方风险降低。'
                'H_one 只向前做一步自由演化。方向与幅值分开判断。',''])
    section('预测两个自然起点的总响应',('C_init','H_init','C_N','H_N','N_vs_init'))
    doc.extend(['init 沿用第 34 步的函数差，N 由零新梯度副本推到相应时刻。'
                '最后一项是 N 相对 init 的半平方风险改善。',''])
    section('完整位移能重建多少自由响应',('cos_Q','B_Q','residual_Q','gain_Q','cos_N','gain_N'),(48,),False)
    doc.extend(['cos 是按每个起点的各读出余弦等权平均。B_Q、residual_Q 是自由响应与重建误差的半平方。'
                'gain 为读取矩相对只用完整位移和日程的风险改善。'
                '重建对照近似的是自由演化。两法相近时，即使都无法预测真实闭环的幅值，也可能很好地相互重建。',''])
    section('换为不同图像上的交叉熵目标',('ce_M_N','ce_M_P','ce_M_Q','ce_H_Q','ce_H_N'),(48,))
    doc.extend(['损失的交叉量与函数内积有不同的单位。所有区间均按起点，只作描述。'
                '[逐个起点](intervention.csv) · [汇总](intervention-summary.csv)',''])
    (out/'intervention.md').write_text('\n'.join(doc),encoding='utf8',newline='\n')
    return rows,summ


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('phase5/state'))
    p.add_argument('--out',type=Path,default=Path('phase5/independent'))
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    r,s=analyze(a.data,a.out,a.partial)
    print('audited',len(r)//3,'intervention records')
