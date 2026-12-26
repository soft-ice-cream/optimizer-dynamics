"""A compact signed table for the main report, standard library only."""
import csv
from html import escape
from pathlib import Path


def render(folder):
    with (folder/'seeds.csv').open(encoding='utf8') as fp:
        raw = list(csv.DictReader(fp))
    with (folder/'paired.csv').open(encoding='utf8') as fp:
        comps = {(r['arm'],r['other']):r for r in csv.DictReader(fp)}
    def fmt(v):
        x = v*1e6
        if x == 0:
            return '0'
        if abs(x)<.01:
            return ('+' if x>0 else '−')+'<0.01'
        return format(x, '+.1f' if abs(x)>=10 else '+.2f').replace('-', '−')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="934" viewBox="0 0 1180 934" role="img" aria-labelledby="title desc">',
           '<title id="title">完整动力学相对各对照的逐起点交叉熵差</title>',
           '<desc id="desc">两个优化器，八个起点，每行一个对照。绿色正值表示完整法使真实后缀上未见样本的损失下降，橙色负值表示升高。</desc>',
           '<rect width="1180" height="934" fill="#ffffff"/>',
           '<g font-family="Inter,Segoe UI,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']
    def txt(x, y, s, size=16, color='#142e41', weight=400, anchor='middle'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" style="font-variant-numeric:tabular-nums">{escape(str(s))}</text>')
    def rect(x,y,w,h,fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}"/>')
    txt(32,43,'第 48 步  ·  完整动力学选向的交叉熵优势',29,weight=650,anchor='start')
    txt(32,76,'对照损失减完整法损失，单位 10⁻⁶ 每样本。每一列对应一个配对起点。',17,'#41586a',anchor='start')
    rect(786,55,18,18,'#c5e8df')
    txt(814,70,'正值  完整法更好',15,'#065744',600,'start')
    rect(978,55,18,18,'#fce0ce')
    txt(1006,70,'负值  对照更好',15,'#973511',600,'start')
    ref = [('base','未改原步'),('now','静态 A'),('pool','静态同样本'),('time','静态等时'),
           ('end','仅预演终点'),('random','等角随机'),('external','删分母反馈')]
    for a, name, y0 in [('W','预热 AdamW',122),('R','RAdam',518)]:
        rows = sorted([r for r in raw if r['arm']==a],key=lambda z:z['seed'])
        assert len(rows)==8
        txt(32,y0,name,21,weight=650,anchor='start')
        for i,r in enumerate(rows):
            txt(231+i*96,y0,r['seed'],15,'#41586a',500)
        txt(1010,y0,'均值',16,weight=600)
        txt(1111,y0,'胜数',16,weight=600)
        for t,(k,label) in enumerate(ref):
            y=y0+16+t*46+int(k=='external')*8
            txt(32,y+26,label,17,'#243f51',500,'start')
            for i,r in enumerate(rows):
                diff = float(r['diff_'+k])
                fg,bg = (('#075748','#d9f0ea') if diff>0 else ('#9a3916','#fbe6da')) if diff else ('#40596b','#e9eef2')
                rect(185+96*i,y,92,42,bg)
                txt(231+i*96,y+27,fmt(diff),16,fg,550)
            c = comps[a,k]
            txt(1010,y+27,fmt(float(c['diff'])),17,weight=600)
            txt(1111,y+27,c['wins']+'/8',17,weight=600)
    txt(32,905,'筛查条件为均值为正且至少 7/8 严格胜出。末行单独检验二阶矩扰动反馈。色块只标记差值方向。',16,'#41586a',anchor='start')
    svg.append('</g></svg>')
    (folder/'differences.svg').write_text('\n'.join(svg)+'\n',encoding='utf8',newline='\n')


if __name__ == '__main__':
    render(Path(__file__).parent/'results')
