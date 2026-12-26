"""Post-hoc two-vector projection limits. See GEOMETRY.md."""
import csv
import json
import math
from pathlib import Path
from . import response as rs


def projections(g, i, j, tol):
    uu, uv, vv = g[0][0], g[0][1], g[1][1]
    if vv <= tol:
        return (0., g[0][i]*g[0][j]/(2*uu), 1) if uu > tol else (0., 0., 0)
    pv = g[1][i]*g[1][j]/(2*vv)
    k = uv/vv
    rr = uu - k*uv
    if rr <= tol:
        return pv, 0., 1
    pr = (g[0][i]-k*g[1][i])*(g[0][j]-k*g[1][j])/(2*rr)
    # Independent inversion of the two-dimensional Gram matrix.
    det = uu*vv-uv*uv
    if det > 1.e-7*uu*vv:
        total = (vv*g[0][i]*g[0][j]+uu*g[1][i]*g[1][j] -
                 uv*(g[0][i]*g[1][j]+g[0][j]*g[1][i]))/(2*det)
        assert math.isclose(total, pv+pr, rel_tol=1.e-7, abs_tol=2.e-12)
    return pv, pr, 2


def analyze(root, out, source):
    rows = []
    index = {(r['arm'], r['seed'], r['part'], r['step']):r for r in source if r['split']=='test'}
    fields = ['A','M','I_v','I_r','inside','outside','H_v','H','gap','split_gain']
    for arm, seed in sorted({k[:2] for k in index}):
        bank = rs.matrices(json.loads((Path(root)/f'conditional-{arm}-{seed}.json').read_bytes()))
        start = []
        for t in rs.STEPS:
            i,j = [rs.ROWS.index([k,t]) for k in (1,2)]
            parts = {}
            for part in rs.PARTS:
                r = index[arm,seed,part,t]
                v,b,rank = projections(bank[part],i,j,r['floor'])
                if rank == 2:
                    assert math.isclose(r['M_r'],b,abs_tol=1.e-12)
                parts[part] = dict(arm=arm,seed=seed,part=part,step=t,rank=rank,
                    A=r['A'],M=r['M'],I_v=v,I_r=b,inside=v+b,outside=r['M']-v-b,
                    H_v=r['H_bv'],H=r['H_bv_cr'],gap=v+b-r['H_bv_cr'],split_gain=0.)
            common, shape, raw = (parts[k] for k in ('mean','shape','raw'))
            split = dict(arm=arm,seed=seed,part='split',step=t,rank=common['rank']+shape['rank'])
            split.update({k:common[k]+shape[k] for k in fields})
            split['split_gain'] = split['H']-raw['H']
            for k in ('A','M'):
                assert math.isclose(raw[k],split[k],abs_tol=1.e-12)
            start.extend([*parts.values(),split])
        rows.extend(start)
        for part in (*rs.PARTS,'split'):
            q = [r for r in start if r['part']==part]
            assert len(q)==13 and len({r['rank'] for r in q})==1
            rows.append(dict(arm=arm, seed=seed, part=part, step='all',rank=q[0]['rank'],
                             **{k:rs.mean(r[k] for r in q) for k in fields}))
    out = Path(out)
    with (out/'geometry.csv').open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,['arm','seed','part','step','rank']+fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    lines = ['# 两个早期向量的预报极限','',
             '追加探索。只读各臂校准齐全后的评价起点。每个时距先在起点内、再在起点间平均，最后按该行平均路径半平方 A 归一，单位为 %。整段先平均 36 至 48 步。正号数和最小秩不归一。','',
             'I 是落在初始两向量张成空间内的可重复量。M−I 在该空间外。H 是已有分时距预报相对零的收益，I−H 是空间内差距。拆分把共同偏移和去均值部分各自预报再合成，最多用四个方向。末列只比较拆分与原始函数。交叉估计可以为负。','',
             '|臂|时段|分量|起点|最小秩|M|I|M−I|仅用 35 步的 H|两次观测的 H|I−H|空间外为正|拆分增益与正号数|',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for arm in rs.ARMS:
        for t in (48,'all'):
            for part in (*rs.PARTS,'split'):
                q=[r for r in rows if (r['arm'],r['step'],r['part'])==(arm,t,part)]
                if not q:
                    continue
                scale=math.fsum(x['A'] for x in q)
                def pct(k):
                    return f"{100*math.fsum(x[k] for x in q)/scale:.2f}" if scale>0 else '—'
                name=rs.LABELS.get(part,'拆分后合成')
                gain=pct('split_gain')+f"（{sum(x['split_gain']>0 for x in q)}/{len(q)}）" if part=='split' else '—'
                lines.append('|'+ '|'.join(map(str,[arm, '整段' if t=='all' else t, name,len(q),
                       min(x['rank'] for x in q),*(pct(k) for k in ('M','inside','outside','H_v','H','gap')),
                       sum(x['outside']>0 for x in q),gain]))+'|')
    if not rows:
        lines+=['','本设备尚无校准已齐的评价起点。']
    lines+=['','每臂最多四个评价起点，按两条独立后续交叉相乘。若秩不足则仅对保留的方向解释。表中的差距是点估计。详见[口径与适用范围](../GEOMETRY.md)。']
    (out/'geometry.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    return rows


def tests():
    u,v = (2,3,0),(1,0,0)
    def gram(a,b):
        x = [a,b,(2,4,3),(3,5,2)]
        return [[sum(i*j for i,j in zip(c,d)) for c in x] for d in x]
    pv,pr,rank = projections(gram(u,v),2,3,1.e-12)
    assert (pv,pr,rank)==(3,10,2)
    assert gram(u,v)[2][3]/2-pv-pr==3
    z=(0,0,0)
    assert projections(gram(z,z),2,3,0)==(0.,0.,0)
    assert projections(gram(v,v),2,3,0)==(3.,0.,1)
    assert projections(gram(v,z),2,3,0)==(0.,3.,1)
