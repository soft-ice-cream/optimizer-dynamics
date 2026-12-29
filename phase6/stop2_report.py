"""Stop-2 calibration selection, attribution summary and immutable freeze."""
from __future__ import annotations
import argparse, hashlib, json, math, statistics, subprocess, sys
from pathlib import Path
from itertools import product
from . import runner as r
from . import preserve
from . import scoring

SEEDS=(7501,7502,7503,7504); LRS=(.001,.002,.003,.005)
STATIC=(.003,.005,.008,.012); CLOSED=tuple((n,x) for n in (.20,.30,.45) for x in (.006,.010))
FIT=r.HERE/'records'/'fit'; STATE=r.HERE/'records'/'state_replace'; OUT=r.HERE/'results'/'stop2_calibration'

def fit_path(s,l,m): return FIT/(f'v3_{s}_{m}_{l:g}.json')
def closed_name(n,x): return f'ClosedLoop-SC-n{n:g}-r{x:g}'
def closed_path(s,l,n,x): return fit_path(s,l,closed_name(n,x))
def default_path(s,l): return fit_path(s,l,r.PROTO)

def read(p):
    # Keep diverged trajectories in the calibration population.  The locked
    # scoring contract assigns them max(log(10), last finite CE), so dropping
    # them here would bias grid selection toward methods that merely survive.
    x=json.loads(p.read_bytes()); assert 0 < x.get('steps',0) <= 6750,p
    return x
def end(x):
    ce,acc,_=scoring.endpoint(x)
    return ce,acc
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def expected():
    bas=[(s,l,m) for s,l,m in product(SEEDS,LRS,(r.COLD,r.WARM,r.RAD))]
    sta=[(s,l,'Static-RelClip-'+f'{q:g}') for s,l,q in product(SEEDS,LRS,STATIC)]
    clo=[(s,l,closed_name(n,q)) for s,l,(n,q) in product(SEEDS,LRS,CLOSED)]
    out=[]
    for s,l,m in bas+sta: out.append(fit_path(s,l,m))
    for s,l,m in clo:
        # default v3 stop-1 files are canonical and already include (0.30,0.006)
        p=default_path(s,l) if m==closed_name(.30,.006) else FIT/(f'v3_{s}_{m}_{l:g}.json')
        out.append(p)
    return out

def write(name,rows):
    import csv
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def choose():
    scores=[]
    for q in STATIC:
        recs=[read(fit_path(s,l,'Static-RelClip-'+f'{q:g}')) for s,l in product(SEEDS,LRS)]
        vals=[end(x)[0] for x in recs]
        scores.append(dict(kind='Static-RelClip',param=f'{q:g}',mean_ce=statistics.mean(vals),median_ce=statistics.median(vals),n=len(vals),n_diverged=sum(bool(x.get('diverged')) for x in recs)))
    closed=[]
    for n,q in CLOSED:
        recs=[]
        for s,l in product(SEEDS,LRS):
            p=default_path(s,l) if (n,q)==(.30,.006) else closed_path(s,l,n,q)
            recs.append(read(p))
        vals=[end(x)[0] for x in recs]
        closed.append(dict(kind='ClosedLoop-SC',nu_star=n,r_star=q,mean_ce=statistics.mean(vals),median_ce=statistics.median(vals),n=len(vals),n_diverged=sum(bool(x.get('diverged')) for x in recs)))
    best_s=min(scores,key=lambda x:x['mean_ce']); best_c=min(closed,key=lambda x:x['mean_ce'])
    assert sum(abs(x['mean_ce']-best_s['mean_ce'])<1e-14 for x in scores)==1
    assert sum(abs(x['mean_ce']-best_c['mean_ce'])<1e-14 for x in closed)==1
    return scores,closed,best_s,best_c

def attribution():
    rows=[]
    for s,l in product(SEEDS,(.001,.003)):
        vals={}
        for v in ('WWW','PPP','WWP','PPW','PWW'):
            if v=='WWW': x=read(fit_path(s,l,r.WARM))
            elif v=='PPP': x=read(fit_path(s,l,r.COLD))
            else: x=read(STATE/f'{s}_{l:g}_{v}.json')
            vals[v]=end(x)
        rows.append(dict(seed=s,lr=l,WWW_ce=vals['WWW'][0],WWP_ce=vals['WWP'][0],PPW_ce=vals['PPW'][0],PWW_ce=vals['PWW'][0],PPP_ce=vals['PPP'][0],second_moment_residual=vals['WWP'][0]-vals['WWW'][0],weight_damage=vals['PWW'][0]-vals['WWW'][0],interaction_remainder=vals['PPW'][0]-vals['WWP'][0]-vals['PWW'][0]+vals['WWW'][0],WWW_acc=100*vals['WWW'][1],WWP_acc=100*vals['WWP'][1],PPW_acc=100*vals['PPW'][1],PWW_acc=100*vals['PWW'][1],PPP_acc=100*vals['PPP'][1]))
    write('state_replacement.csv',rows); return rows

def distributions(paths):
    rows=[]
    for p in paths:
        x=read(p); method=x['method'];
        for period,(a,b) in {'tail':(2251,6750),'all':(1,6750)}.items():
            q=x['trajectory'][a-1:b]
            # ``K`` is stored by the locked runner inside the probe payload,
            # while ``K_bar`` is a top-level per-step state.  Keep both
            # summaries so the tail report cannot silently omit the measured
            # effective-curvature samples.
            for col in ('K','K_bar','eta_eff','u_applied'):
                if col == 'K':
                    z=[float(v['probe'][col]) for v in q
                       if v.get('probe') is not None and v['probe'].get(col) is not None]
                else:
                    z=[float(v[col]) for v in q if v.get(col) is not None]
                if not z: continue
                z.sort(); quant=lambda t:z[min(len(z)-1,int(t*(len(z)-1)))]
                rows.append(dict(file=p.name,method=method,seed=x['seed'],lr=x['eta_max'],period=period,metric=col,n=len(z),p05=quant(.05),median=quant(.5),p95=quant(.95),minimum=z[0],maximum=z[-1],eta_lt_1e6=sum(v<1e-6 for v in z) if col=='eta_eff' else 0))
    write('tail_distributions.csv',rows); return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--freeze',action='store_true',required=True); ap.parse_args()
    assert r.stamp()['runner.py']=='cd6c91c859c0c4675256a48361e5c287315ee369b75608aa6bad55ad99281788'
    # The blind seeds must be absent from every stop-2 record tree, not only
    # the fit directory.  This catches an accidental partial blind run before
    # the immutable calibration file is created.
    all_record_files = list((r.HERE/'records').rglob('*'))
    assert not (r.HERE/'records'/'test').exists()
    assert not any(any(str(seed) in p.name for seed in range(7601, 7609))
                   for p in all_record_files if p.is_file())
    preserve.check()
    paths=expected(); missing=[str(p) for p in paths if not p.exists()]
    if missing: raise SystemExit('missing calibration records: '+str(missing[:8]))
    state=list(STATE.glob('*.json')); assert len(state)==12,state
    scores,closed,best_s,best_c=choose(); attr=attribution(); dists=distributions(paths)
    rows=[]
    for p in sorted(set(paths+[x for x in STATE.glob('*.json')])):
        rows.append(dict(path=p.relative_to(r.HERE).as_posix(),sha256=sha(p),bytes=p.stat().st_size))
    write('calibration_manifest.csv',rows)
    cfg=dict(schema='phase6-frozen-v3-stop2',runner_sha256=r.stamp()['runner.py'],plan_sha256=r.stamp()['PLAN_v3.md'],calibration_seeds=list(SEEDS),learning_rates=list(LRS),static_grid=list(STATIC),closed_grid=[dict(nu_star=n,r_star=q) for n,q in CLOSED],static_selection=best_s,closed_selection=best_c,lambda_step=.05,records_sha256={x['path']:x['sha256'] for x in rows},blind_seeds_forbidden=list(range(7601,7609)))
    subprocess.run([sys.executable,'-B','-m','phase5.verify','--check'],cwd=r.ROOT,check=True)
    fp=r.HERE/'frozen_config.json'; assert not fp.exists(); fp.write_text(json.dumps(cfg,indent=2,sort_keys=True),encoding='utf8')
    report=['# 第六阶段 v3 · 停靠点 2 校准报告','','停靠点 1 的 16 条轨迹直接复用。补齐 7501–7504 × {0.001, 0.002, 0.003, 0.005} 的三种基线、Static-RelClip 四点网格和 ClosedLoop-SC 六点网格。未运行 7601–7608，未运行 1126 步冲击。','',f"Static 最优参数：{best_s}",f"ClosedLoop 最优参数：{best_c}",'','## Static 网格']
    report += ['|参数|平均终点 CE|中位数 CE|发散数|','|---|---:|---:|---:|']+[f"|{x['param']}|{x['mean_ce']:.8f}|{x['median_ce']:.8f}|{x['n_diverged']}|" for x in scores]
    report += ['','## ClosedLoop 网格','|nu*|r*|平均终点 CE|中位数 CE|发散数|','|---:|---:|---:|---:|---:|']+[f"|{x['nu_star']}|{x['r_star']}|{x['mean_ce']:.8f}|{x['median_ce']:.8f}|{x['n_diverged']}|" for x in closed]
    report += ['','## 第 32 步状态替换归因','结果见 [state_replacement.csv](state_replacement.csv)。二阶矩残留为 WWP−WWW，权重表征损伤为 PWW−WWW，交互余项为 PPW−WWP−PWW+WWW。']
    report += ['','## 尾期读法','`tail_distributions.csv` 同时报告 K 和 K_bar 的 p05、median、p95。余弦末拍 `eta_eff < 1e-6` 的条目单独计数，不能把这些 FP32 舍入底噪当作曲率消失。']
    report += ['','## 锁定状态',f"冻结文件包含 {len(rows)} 条记录的 SHA-256。`frozen_config.json` 已写入。盲测种子未触碰。执行 `python -B -m phase5.verify --check` 后停在此处。"]
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    print(json.dumps({'static':scores,'closed':closed,'best_static':best_s,'best_closed':best_c,'records':len(rows)},indent=2))

if __name__=='__main__': main()
