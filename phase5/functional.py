"""Signed scalar transfer and function-valued response. Standard library only."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

from . import predict


def csv_write(path, rows):
    assert rows
    with path.open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: format(v,'.13g') if type(v)==float else v for k,v in row.items()})


def pair_mean(rows):
    assert len(rows) == 2
    return {k: mean(row[k] for row in rows) for k in rows[0]}


def metrics(g, t):
    # The earlier function and all later functions are queried on identical D_j.
    infos = []
    for old, now in zip(g['function']['34'], g['function'][str(t)], strict=True):
        assert len(old) == 5 and all(z == old[0] for z in old)
        a = old[0]
        b, c, e, u, v = now
        scale = max(a,b,c,1e-20)
        assert min(a,b,c) >= 0 and all(math.isfinite(x) for x in now)
        assert max(u*u-a*b, v*v-a*c, e*e-b*c) < 1e-11*scale**2
        det = a*(b*c-e*e)-u*(u*c-e*v)+v*(u*e-b*v)
        assert det >= -1e-10*scale**3
        # A conditional oracle may choose one scalar per *entire* probe bank.
        # Both factors use this bank, but their future sequences are independent.
        along=(u*v/a)/2 if a>0 else 0.
        infos.append(dict(B=a/2, A=(b+c)/4, M=e/2, C=(u+v)/4,
                          parallel=along,orthogonal=e/2-along))
    info = pair_mean(infos)
    B, A, M, C = (info[k] for k in ('B','A','M','C'))
    # For population mean CE, pair different D_j. Same D_j gives another target.
    d, v = g['delta']['34'], g['delta'][str(t)]
    assert d[:2] == d[2:]
    cf = (d[0]*(v[1]+v[3])+d[1]*(v[0]+v[2]))/8
    same = (d[0]*(v[0]+v[2])+d[1]*(v[1]+v[3]))/8
    assert A >= abs(M)-1.e-12 and (A+M)*B/2 >= C*C-1.e-12
    # CE is sqrt(2)-Lipschitz on centered logits. Norm uses mean over 10 classes.
    assert sum(x*x for x in v)/8 <= 20*A+1e-12
    if t==34:
        assert A==M==B==C and math.isclose(cf,d[0]*d[1]/2,abs_tol=1e-15)
    return dict(**info, interaction=A-M, ce_cross=cf, ce_same=same)


def calibrate(directory):
    """Read only the 16 calibration records. No test path is opened."""
    jobs, sources, backend = predict._read_panel(directory, 'fit')
    coeffs = {}
    for arm in 'WR':
        coeffs[arm] = {}
        for t in (34,38,48):
            obs = [metrics(g,t) for seed in predict.FIT_SEEDS for g in jobs[arm,seed]]
            b,c = [mean(x[k] for x in obs) for k in ('B','C')]
            coeffs[arm][str(t)] = c/b if b else 0.
    return dict(backend=backend,sources=sources,coeffs=coeffs)


def dump_fit(directory,target):
    obj = calibrate(directory)
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)+'\n'
    if target.exists():
        assert target.read_bytes() == data.encode('utf8')
    else:
        with target.open('x',encoding='utf8',newline='\n') as f:
            f.write(data)
    return obj


def stats(xs):
    n = len(xs)
    assert n>0
    mu = mean(xs)
    loo = [(math.fsum(xs)-v)/(n-1) for v in xs] if n>1 else [mu]
    # Small-panel t intervals are descriptive, conditional on the fitted mapping.
    critical = {8:2.364624251,16:2.131449546}.get(n)
    err = critical*stdev(xs)/math.sqrt(n) if critical else None
    return dict(n=n,mean=mu,median=median(xs),wins=sum(v>0 for v in xs),
                loo_min=min(loo),loo_max=max(loo),
                low=mu-err if err is not None else None,high=mu+err if err is not None else None)


def evaluate(directory, model, dest, partial=False):
    directory,dest = Path(directory),Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    fitted = calibrate(directory)
    if isinstance(model,(str,Path)):
        model=json.loads(Path(model).read_bytes())
    assert fitted == model
    rows=[]
    detail=[]
    for split,seeds in [('fit',predict.FIT_SEEDS),('test',predict.TEST_SEEDS)]:
        for arm in 'WR':
            for seed in seeds:
                file = directory/f'memory-{arm}-{seed}.json'
                if not file.exists() and partial:
                    continue
                job = json.loads(file.read_bytes())
                assert (job['seed'],job['arm'],job['split'],job['backend']) == (seed,arm,split,model['backend'])
                for t in (34,38,48):
                    k = model['coeffs'][arm][str(t)]
                    meta=dict(backend=job['backend'],arm=arm,seed=seed,split=split,step=t,k=k)
                    panels=[]
                    for g in job['groups']:
                        d=metrics(g,t)
                        H=2*k*d['C']-k*k*d['B']
                        one=2*d['C']-d['B']
                        d.update(H=H, raw=one, gain_vs_raw=H-one, risk=d['M']-H,
                                 coefficient_gap=d['parallel']-H)
                        assert math.isclose(d['risk'],d['orthogonal']+d['coefficient_gap'],abs_tol=2e-14)
                        alt = d['M'] - 2*k*d['C'] + k*k*d['B']
                        assert math.isclose(alt,d['risk'],rel_tol=1.e-10,abs_tol=1.e-12)
                        detail.append(dict(**meta,i=g['i'],**d))
                        panels.append(d)
                    rows.append(dict(**meta,**pair_mean(panels)))
    summary=[]
    doc=['# 第 34 步的输出差能预报后面的函数变化吗','',
         '按图像和类别平均中心化 logits 内积，报告半平方与半内积的原始数值。'
         '每臂先用八个校准起点锁定 k。H 是在新起点用 k 倍即时变化预报时，相对零预测的交叉半风险降低。'
         '最后一列以直接沿用第 34 步输出差作为对照。均值后括号内是严格为正的起点数。','',
         '|优化器|集合|步|k|给定后续 A|跨后续 M|同向内积 C|H|相对照搬的改善|',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in 'WR':
        for split in ('all','fit','test'):
            for t in (34,38,48):
                sub=[r for r in rows if r['arm']==arm and r['step']==t and (split=='all' or r['split']==split)]
                if not sub:
                    continue
                table={}
                for field in ('B','A','M','C','interaction','ce_cross','ce_same','H','raw','gain_vs_raw','risk',
                              'parallel','orthogonal','coefficient_gap'):
                    z=stats([r[field] for r in sub])
                    table[field]=z
                    summary.append(dict(arm=arm,split=split,step=t,metric=field,k=sub[0]['k'],**z))
                if split=='all' or (t==34 and split=='fit'):
                    continue
                def show(k):
                    z=table[k]
                    return f"{z['mean']:+.5g} ({z['wins']}/{z['n']})"
                doc.append(f"|{arm}|{'盲测' if split=='test' else '校准'}|{t}|{sub[0]['k']:.5f}|"+
                           '|'.join(show(k) for k in ('A','M','C','H','gain_vs_raw'))+'|')
    doc.extend(['','## 追加的方向分解','',
                '对每个固定读出组，沿初始变化方向投影再对不同后续取内积。'
                '下表只用盲测起点。可重复响应 M 等于方向内与方向外之和。'
                '即使知道该起点的条件均值和所有查询图像，单个倍率能利用的部分也只在原方向上。'
                '最后一列是原方向上理想倍率与实际冻结倍率的估计收益差。每个估计都可能受抽样误差影响。','',
                '|优化器|步|可重复 M|原方向内|原方向外|倍率差距|',
                '|---|---:|---:|---:|---:|---:|'])
    for arm in 'WR':
        for t in (38,48):
            test=[r for r in rows if r['arm']==arm and r['step']==t and r['split']=='test']
            if test:
                doc.append(f"|{arm}|{t}|"+'|'.join(f"{mean(x[k] for x in test):+.5g}"
                           for k in ('M','parallel','orthogonal','coefficient_gap'))+'|')
    doc.extend(['','## 如何读这个结果','',
                '第 34 步用来验证同图内积、时间下标和因子。此时 A、M、C 逐组相等。'
                '第 38 步是辅助滞后，第 48 步用来判断这个次要问题。校准集上的收益含拟合偏差。'
                '总风险改善与即时输出差和真实响应的方向、尺度都有关系，M 本身不保证某个预报器能赢。','',
                '在 [汇总](functional-summary.csv) 中，low、high 只在完整的 8 或 16 起点上给出描述性 t 区间。'
                '对预测只解释盲测，不能把校准数据混在里面评估泛化。ce_cross 先更换读出，再计算与第 34 步的有符号交叉量。'
                'ce_same 使用同一组图片，包含样本特定的相关性。两者单位为每图交叉熵的平方，不能与 logits 直接比较。','',
                '[事前定义](../FUNCTION.md) · [每个起点](functional.csv) · [每一组](functional-groups.csv)',''])
    for file,data in [('functional',rows),('functional-groups',detail),('functional-summary',summary)]:
        csv_write(dest/(file+'.csv'),data)
    (dest/'functional.md').write_text('\n'.join(doc),encoding='utf8',newline='\n')
    return rows,summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    if args.out:
        a,b=evaluate(args.data,args.model,args.out,args.partial)
        print('verified',len(a),'rows',len(b),'summaries')
    else:
        print(dump_fit(args.data,args.model)['coeffs'])
