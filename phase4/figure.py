"""Deterministic, text-only-source SVGs of the experimental measurements."""
from html import escape
from statistics import mean
import math
import xml.etree.ElementTree as ET
from phase4.audit import require

DARK='#132f43'
MUTED='#445e70'
GREEN='#006653'
ORANGE='#9a390e'
BLUE='#255893'
FILL='#eaf0f4'


class Drawing:
    def __init__(self,w,h,title,desc):
        self.s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
                f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
                f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
                '<g font-family="Inter,Segoe UI,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif" style="font-variant-numeric:tabular-nums">']

    def text(self,x,y,s,size=17,fill=DARK,bold=400,anchor='middle'):
        self.s.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" fill="{fill}" font-weight="{bold}">{escape(str(s))}</text>')

    def rect(self,x,y,w,h,fill,r=3):
        self.s.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{fill}"/>')

    def circle(self,x,y,r,fill):
        self.s.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}"/>')

    def save(self,p):
        data='\n'.join(self.s+['</g></svg>'])+'\n'
        ET.fromstring(data)
        p.write_text(data,encoding='utf8',newline='\n')


def fmt(x):
    if x==0:
        return '0'
    if abs(x)<.005:
        return ('+' if x>0 else '−')+'<0.005'
    return format(x,'+.2f' if abs(x)<10 else '+.1f').replace('-','−')


def evidence(rows,out):
    title='从可重复响应到实际损失改善'
    doc=Drawing(1200,1058,title,'两种优化器分别给出八个初始化的响应交叉积、局部增益符号及额外方向在另两条后续训练上的交叉熵收益。')
    txt=doc.text
    txt(34,45,title,29,DARK,650,'start')
    txt(34,78,'第 33 步选择方向，第 48 步评价。每行同一个起点，1、2 用于预演，3、4 用于评价。',18,MUTED,400,'start')
    # First block shows signed estimates, second shows actual CE differences.
    cols=[('Z','Z',1e12),('J12','J 预演',1e6),('J34','J 评价',1e6),('J','J 六对',1e6),
          ('diff_full_ref','固定静态',1e6),('diff_full_pool','同样本',1e6),('diff_full_all','全部静态',1e6),
          ('diff_full_end','只看终点',1e6),('diff_full_base','原步',1e6),('diff_corr_all','修正法',1e6)]
    xx=[183,282,381,480,603,702,801,900,999,1116]
    for x,w,legend in [(135,394,'传播正交分量与局部斜率'),(555,492,'对照损失减完整法损失'),(1068,96,'另一个动作')]:
        doc.rect(x,99,w,35,FILL)
        txt(x+w/2,122,legend,15,DARK,600)
    for arm,label,y0 in [('W','AdamW',170),('R','RAdam',580)]:
        group=sorted([row for row in rows if row['arm']==arm],key=lambda z:z['seed'])
        require(len(group)==8,'figure requires eight starts')
        txt(79,y0,label,18,DARK,650)
        for x,(_,name,_) in zip(xx,cols,strict=True):
            txt(x,y0,name,16,MUTED,600)
        for i,z in enumerate(group):
            y=y0+12+i*38
            txt(79,y+23,z['seed'],16,MUTED)
            for t,(x,(k,name,scale)) in enumerate(zip(xx,cols,strict=True)):
                val=z[k]*scale
                if t<4:
                    fg,bg=(BLUE,'#e8f0fa') if val>0 else (MUTED,'#f0f2f4')
                else:
                    fg,bg=(GREEN,'#ddf3ec') if val>0 else (ORANGE,'#fce7da')
                if val==0:
                    fg,bg=MUTED,'#f1f4f6'
                doc.rect(x-47,y,94,34,bg)
                txt(x,y+23,fmt(val),15,fg,550)
        y=y0+340
        txt(79,y,'正值数',15,DARK,550)
        for x,(k,_,_) in zip(xx,cols,strict=True):
            txt(x,y,str(sum(v[k]>0 for v in group))+'/8',16,DARK,600)
    doc.rect(34,947,1132,1,'#cfdce5',0)
    txt(34,976,'Z 的单位是 10^(-12) nats^2，其他列的单位是 10^(-6) nats。蓝色只表示估计为正，不能单独判定改进。',16,MUTED,400,'start')
    txt(34,1004,'绿色正值表示候选降低交叉熵，橙色负值表示候选升高交叉熵。修正法列为全部静态损失减修正法损失。',16,MUTED,400,'start')
    txt(34,1032,'AdamW 使用线性预热。六对只用于估计一个起点上的均值，不能充当六个独立起点。',16,MUTED,400,'start')
    doc.save(out/'evidence.svg')


def losses(rows,out):
    title='自己的预演算出的优势，换一组未来还剩多少'
    D=Drawing(1140,758,title,'按三种配对的对称一阶诊断。蓝点是预演内优势，方块是相同方向转到另一组未来时的收益。')
    txt=D.text
    txt(32,46,title,28,DARK,650,'start')
    txt(32,78,'相对各个对照的平均一阶交叉熵改善，单位 10^(-6) nats/图。每个起点的三种分组等权平均。',17,MUTED,400,'start')
    D.circle(43,112,6,BLUE)
    txt(60,118,'在选向的两条轨迹上评价',16,BLUE,500,'start')
    D.rect(338,106,12,12,GREEN,1)
    txt(360,118,'换两条轨迹后仍有正收益',16,GREEN,500,'start')
    D.rect(628,106,12,12,ORANGE,1)
    txt(650,118,'换两条轨迹后收益为负',16,ORANGE,500,'start')
    methods=[('ref','固定静态'),('pool','同样本静态'),('all','全部静态'),('end','只看终点')]
    series=[]
    for arm in 'WR':
        g=[v for v in rows if v['arm']==arm]
        require(len(g)==8,'figure requires 8 seeds')
        for k,name in methods:
            a,b=[1e6*mean(v[p+'_'+k] for v in g) for p in ('self','gain')]
            series.append((arm,name,a,b))
    scale=max(5,max(abs(v) for r in series for v in r[2:]))
    step=math.ceil(scale/10)*5
    def axis(v):
        return 515+v/(2*step)*325
    txt(944,161,'自身',16,BLUE,600)
    txt(1051,161,'迁移',16,MUTED,600)
    for n in range(-2,3):
        x=axis(n*step)
        D.rect(x-0.7,179,1.4,486,'#7990a2' if n==0 else '#e4ecf1',0)
        txt(x,161,str(n*step).replace('-','−'),15,MUTED)
    for i,(arm,name,a,b) in enumerate(series):
        y=228+(i//4)*258+(i%4)*54
        if i%4==0:
            txt(32,y-26,'预热 AdamW' if arm=='W' else 'RAdam',18,DARK,650,'start')
        txt(32,y+6,name,16,MUTED,500,'start')
        x1,x2=axis(a),axis(b)
        sign=GREEN if b>0 else (ORANGE if b<0 else MUTED)
        D.rect(min(x1,x2),y-1.5,abs(x1-x2),3,'#94a9bd',1)
        D.circle(x1,y,7,BLUE)
        D.rect(x2-5.5,y-5.5,11,11,sign,1)
        txt(944,y+6,fmt(a),17,BLUE,600)
        txt(1051,y+6,fmt(b),17,sign,600)
    txt(32,708,'同一批数据用于选向和评价时，完整法的一阶优势由最优性保证。右列检验另一组独立激励上的方向。',16,MUTED,400,'start')
    txt(32,736,'此图是补充诊断，主实验的有限干预只用第 1、2 条选向，在第 3、4 条上评价。',16,MUTED,400,'start')
    D.save(out/'transfer.svg')
