"""Generate complete tables from the two run files, with no simulator access."""
from pathlib import Path
import json,csv
HERE=Path(__file__).resolve().parent
def main():
    maps={'one':'单条未来','two':'两条平均','three':'三条平均','step':'一步平均流',
        'orbit':'整段平均轨道','linear':'无耦合递推','raw3':'原坐标 3 步','raw4':'原坐标 4 步',
        'raw4_guard':'原坐标 4 步加保护','raw8':'原坐标 8 步'}
    results=[]
    allrows=[]
    for tag,title in [('short','短期'),('long','较长时间')]:
        rec=json.loads((HERE/f'cost_{tag}.json').read_text())
        t=rec['times_s']
        title+='，间隔 '+', '.join(map(str,rec['grid']))+' 帧'
        results+=['## '+title,'',
        '| 方法 | 三矩方差 | 半梯度方差 | 每次总用时 μs | 三矩效率 | 半梯度效率 |',
        '|---|---:|---:|---:|---:|---:|']
        for key,stats in rec['rows'].items():
            for k,m in stats['methods'].items():
                allrows.append(dict(tag=tag,group=key,n=stats['n'],name=k,total_us=t[k]*1.e6,
                    **{a:v for a,v in m.items() if type(v)!=list}))
                if key=='all':
                    results.append('| %s | %.6f | %.6f | %.2f | %.2f | %.2f |'%(
                        maps[k],m['var'],m['grad'],t[k]*1.e6,m['var_eff'],m['grad_eff']))
        if tag=='long':results+=['| 原坐标 4 步 | 失败 | 失败 | — | — | — |']
        results+=['','下表的每个单元格给出三矩方差和输出系数半梯度方差。所有方法使用相同起点。','',
           '| 方法 | 独钟无线性耦合力（66） | 独钟且有耦合（58） | 共钟无耦合（74） | 共钟且有耦合（58） |'.replace('无线性耦合力','无耦合'),
           '|---|---:|---:|---:|---:|']
        for k in rec['rows']['all']['methods']:
            by=[]
            for i in (0,1):
                for j in (0,1):
                    m=rec['rows'][f'shared{i}_coupled{j}']['methods'][k]
                    by.append('%.6f / %.6f'%(m['var'],m['grad']))
            results.append('| '+maps[k]+' | '+' | '.join(by)+' |')
        results+=['','一步平均流的条件方差除以对照的条件方差。小于 1 表示一步平均流方差更低。按起点配对重抽样 10,000 次，区间为描述性 95% 分位区间。','',
            '| 对照 | 三矩方差比与区间 | 半梯度方差比与区间 |',
            '|---|---:|---:|']
        for k in t:
            if k=='step':continue
            cols=[]
            for a in rec['paired']:
                if a['baseline']==k:
                    cols.append('%.4f [%.4f, %.4f]'%(a['ratio'],*a['ci']))
            results+=['| '+maps[k]+' | '+' | '.join(cols)+' |']
        results+=['']
    (HERE/'成本与可靠性分组表.md').write_text('# 训练期分组与效率核查\n\n配套的统计口径与限制见 [成本与可靠性说明](成本与可靠性说明.md)。\n\n'+'\n'.join(results),encoding='utf8')
    with (HERE/'cost_by_group.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=allrows[0].keys());w.writeheader();w.writerows(allrows)
if __name__=='__main__':main()
