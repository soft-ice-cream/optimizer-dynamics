"""Rebuild independent response estimates and check the two implementation paths."""
import json
import math
from pathlib import Path
from statistics import median

from . import functional, predict, statistical


def check_scores(directory, dest, partial):
    """Stored predictions and explicit cross products vs the 2x2 contrast transform."""
    directory=Path(directory)
    starts=statistical.process(directory,dest,partial)
    detail,again=statistical.load(directory,partial)
    assert again==starts
    paired={(d['arm'],d['seed'],d['step']):d for d in starts}
    indexed={(d['arm'],d['seed'],d['step'],d['i']):d for d in detail}
    errors=[]
    for f in directory.glob('memory-*.json'):
        job=json.loads(f.read_bytes())
        for g in job['groups']:
            for key,delta in g['delta'].items():
                a,b,c,d=delta
                lines=indexed[job['arm'],job['seed'],int(key),g['i']]
                checks={'A':(a*b+c*d)/4,'M':(a*d+b*c)/4,
                        'BD':(a*c+b*d-a*d-b*c)/4,'BSD':(a-b-c+d)**2/8,
                        'AM':(a-c)*(b-d)/4,'total':sum(z*z for z in delta)/8}
                for k,y in checks.items():
                    errors.append(abs(y-lines[k]))
                    assert math.isclose(y,lines[k],abs_tol=3.e-18,rel_tol=3.e-11), (f,k,y,lines[k])
    ntest=sum(1 for _,s,t in paired if s in predict.TEST_SEEDS and t==48)
    if ntest:
        model=predict.load_model(directory.parent/f'model-{directory.name}.json')
        res=predict.score_model(model,directory,partial=partial)
        assert res['all_recorded'] and len(res['starts'])==ntest
        for item in res['starts']:
            row=paired[item['arm'],item['seed'],48]
            for k,y in item['risk'].items():
                errors.append(abs(row['R_'+k]-y))
            for k,n in [('G','Z-X'),('H','Z-zero'),('X0','X-zero'),('Z_grad','Z-grad'),
                        ('Z_move','Z-move'),('Z_brier','Z-brier'),('Z_raw','Z-raw')]:
                errors.append(abs(row[k]-item['gain'][n]))
    err=max(errors)
    assert err < 1e-14
    print(directory.name,'recomputed',len(errors),'checks, max absolute error',f'{err:.3g}')
    return paired


def hardware(panels, dest):
    p,q=panels['cpu'],panels['cuda']
    keys=sorted(p.keys() & q.keys())
    assert keys
    records=[]
    for a,s,t in keys:
        for name in ('A','M','G','H','X0','choice_Z','choice_G','Af','Mf','Cf','Hf'):
            v,w=[jobs[a,s,t].get(name) for jobs in (p,q)]
            if v is None or w is None:
                continue
            records.append(dict(arm=a,seed=s,step=t,metric=name,cpu=v,cuda=w,
                                absolute=abs(v-w),same_sign=int((v>0)-(v<0)==(w>0)-(w<0))))
    functional.csv_write(dest/'hardware.csv', records)
    doc=['# 同编号的两种计算环境','',
         f'可比较 {len(keys)//3} 组优化器与起点。相同编号的两份结果共享抽样设计，不能增加独立样本量。'
         'W 和 R 各自在每个设备上重新校准。原始文件中的计时含诊断和计算摘要，不作为部署耗时。','',
         '下表为第 48 步。A、M、G、H、X0 是损失平方单位，choice 是 nats/图，带 f 的量是函数内积单位。'
         'G 和 H 比较预测交叉风险，Hf 评价按第 34 步函数差乘以本设备冻结系数的改善。','',
         '|量|同号|最大绝对偏差|中位绝对偏差|符号不同的起点|',
         '|---|---:|---:|---:|---|']
    for name in ('A','M','G','H','X0','choice_Z','choice_G','Af','Mf','Cf','Hf'):
        part=[r for r in records if r['step']==48 and r['metric']==name]
        if not part: continue
        diff=[z['absolute'] for z in part]
        ids=[f"{z['arm']}{z['seed']}" for z in part if not z['same_sign']]
        doc.append(f"|{name}|{len(part)-len(ids)}/{len(part)}|{max(diff):.5g}|{median(diff):.5g}|"
                   f"{'、'.join(ids) if ids else '无'}|")
    doc.extend(['','接近零的符号可被舍入改变。不同软件环境和 CPU 路径的初始值及第 33 步状态无逐位相同要求。'
                '预报一致不能证明方法有效。见[逐项数值](hardware.csv)和[采样复核](../REDRAW.md)。',''])
    (dest/'hardware.md').write_text('\n'.join(doc),encoding='utf8',newline='\n')
    return records


def panel(data, out, partial):
    primary=check_scores(data,out,partial)
    fit=data.parent/f'kernel-{data.name}.json'
    if fit.exists():
        rows,summaries=functional.evaluate(data,fit,out,partial=partial)
        for d in rows:
            r=primary[d['arm'],d['seed'],d['step']]
            for k in ('A','M','C','H'):
                if k!='H' or d['split']=='test':
                    r[k+'f']=d[k]
    return primary
