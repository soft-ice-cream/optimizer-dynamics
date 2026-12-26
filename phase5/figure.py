"""Small static scientific figures. Each point or bar is computed from an archived row."""
from html import escape
from pathlib import Path
from statistics import mean
import math

INK='#17283d'
GRAY='#52667e'
GRID='#dae3ea'
BLUE='#18639b'
TEAL='#007568'
RED='#b0412d'
ORANGE='#a15b07'
PURPLE='#805ba3'
NAMES=dict(W='预热 AdamW',R='RAdam')


class Drawing:
    def __init__(self,w,h,title,desc):
        self.lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
                    f'<title>{escape(title)}</title><desc>{escape(desc)}</desc>',
                    f'<rect width="{w}" height="{h}" x="0" y="0" fill="#ffffff"/>',
                    '<g font-family="Segoe UI, Noto Sans CJK SC, Microsoft YaHei, sans-serif" font-variant-numeric="tabular-nums">']
        self.text(30,41,title,24,INK,650)
        self.text(30,72,desc,15,GRAY)

    def text(self,x,y,s,size=15,color=INK,b=400,align='start'):
        self.lines.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{b}" fill="{color}" text-anchor="{align}">{escape(s)}</text>')

    def line(self,x1,y1,x2,y2,color=GRID,width=1,dash=''):
        style=f' stroke-dasharray="{dash}"' if dash else ''
        self.lines.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}"{style}/>')

    def point(self,x,y,color,r=4):
        self.lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')

    def rect(self,x,y,w,h,color):
        self.lines.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')

    def save(self,file):
        Path(file).write_text('\n'.join(self.lines+['</g></svg>','']),encoding='utf8',newline='\n')


def function_panel(panel,path):
    tests=[d for d in panel.values() if d['split']=='test' and 'Hf' in d]
    if len(tests)!=48:
        return
    data=[]
    for t in (38,48):
        for arm in 'WR':
            q=[r for r in tests if r['arm']==arm and r['step']==t]
            assert len(q)==8
            a=mean(z['Af'] for z in q)
            m,h=[mean(z[k] for z in q)/a for k in ('Mf','Hf')]
            data.append((t,arm,m,h,sum(r['Hf']>0 for r in q)))
    lo=min(-.2,math.floor(min(min(m,h) for _,_,m,h,_ in data)*5)/5)
    hi=max(1.,math.ceil(max(max(m,h) for _,_,m,h,_ in data)*5)/5)
    def xx(v):
        return 210+535*(v-lo)/(hi-lo)
    fig=Drawing(1050,523,'同一批次留下多少可重复的影响，提前能预测多少？',
                '独立盲测，每种优化器 8 个起点。以给定后续训练时的函数响应半平方 A 为单位，先平均再相除。')
    for x,c,label in [(32,BLUE,'换一段后续仍保留的响应 M / A'),(365,TEAL,'用第 34 步输出差预测的改善 H / A')]:
        fig.rect(x,98,20,11,c)
        fig.text(x+30,109,label,15,c,600)
    fig.text(978,109,'预测优于零',14,GRAY,500,'middle')
    for i in range(round(lo*5),round(hi*5)+1):
        x=xx(i/5)
        fig.line(x,134,x,418,INK if i==0 else GRID,1.1 if i==0 else 1)
        fig.text(x,445,f'{20*i}%',14,GRAY,400,'middle')
    for i,(t,arm,m,h,hits) in enumerate(data):
        y=156+70*i+(28 if i>=2 else 0)
        if i==2:
            fig.line(30,y-52,1020,y-52)
        fig.text(30,y+10,f'{t} 步',15,GRAY)
        fig.text(97,y+10,NAMES[arm],15,INK,600)
        for off,v,c in [(-13,m,BLUE),(9,h,TEAL if h>=0 else RED)]:
            left,right=sorted((xx(0),xx(v)))
            fig.rect(left,y+off,right-left,14,c)
            fig.text(860,y+off+13,f'{100*v:+.1f}%',16,c,600,'end')
        fig.text(978,y+11,f'{hits}/8',18,INK,600,'middle')
    fig.text(30,479,'预测只将第 34 步的函数差乘以校准组确定的系数。H 小于零，表示比预测“没有影响”误差更大。',15,GRAY)
    fig.text(30,504,'函数差是同一图像上的类别分数差，已逐图减去类别均值。比值是样本估计，不能解释为准确率。',15,GRAY)
    fig.save(path/'function.svg')


def loss_panel(panel,path):
    tests=[d for d in panel.values() if d['split']=='test' and d['step']==48]
    if len(tests)!=16:
        return
    fields=[('X0','即时特征相对零'),('H','加入自由响应后相对零'),('G','自由响应的额外改善')]
    records=[]
    for a in 'WR':
        group=sorted((r for r in tests if r['arm']==a),key=lambda r:r['seed'])
        assert len(group)==8
        for k,label in fields:
            values=[r[k]*1.e6 for r in group]
            records.append((a,label,values))
    maximum=max(max(map(abs,x)) for _,_,x in records)
    assert maximum>0
    scale=10**math.floor(math.log10(maximum/3))
    step=next(i*scale for i in (1,2,2.5,5,10,20) if i*scale*3>=maximum)
    def axis(v):
        return 550+v/step*89
    f=Drawing(1050,584,'第 48 步的损失预测在新起点上有没有改善？',
              '每个点代表一个独立起点，两组先等权平均。正值表示交叉风险降低。结果已乘 100 万，原单位是每图损失的平方。')
    f.text(30,108,'预测对照',15,GRAY)
    f.text(931,108,'均值',15,GRAY,400,'end')
    f.text(1004,108,'正值数',15,GRAY,400,'middle')
    for i in range(-3,4):
        u=axis(i*step)
        f.line(u,125,u,483,INK if not i else GRID,1.2 if not i else 1)
        f.text(u,510,f'{i*step:g}',14,GRAY,400,'middle')
    for j,(a,label,x) in enumerate(records):
        y=153+j*58+(28 if j>=3 else 0)
        if j==3:
            f.line(30,y-43,1020,y-43)
        f.text(30,y+5,label,15,INK)
        f.text(217,y+5,a,16,GRAY,600)
        for off,value in enumerate(x):
            f.point(axis(value),y+(off-3.5)*4.8,TEAL if value>0 else RED,3.35)
        avg=mean(x)
        f.line(axis(avg),y-19,axis(avg),y+19,INK,2.6)
        f.text(931,y+5,f'{avg:+.3g}',16,TEAL if avg>0 else RED,600,'end')
        f.text(1004,y+5,f'{sum(v>0 for v in x)}/8',16,INK,600,'middle')
    f.text(30,545,'深色短线表示 8 个起点的均值。每行由上至下依次是 7201 至 7208，W 为预热 AdamW，R 为 RAdam。',15,GRAY)
    f.text(30,570,'“额外改善”比较加入和未加入自由响应的预报。对每个起点，它等于前两行中第二行减去第一行。',15,GRAY)
    f.save(path/'loss.svg')


def profile(rows,path):
    test=[r for r in rows if r['split']=='test']
    if len(test)!=2*4*3*13:
        return
    # Normalize by mean conditional output energy at each time, never mean of ratios.
    def ratio(a,t,part,y):
        z=[r for r in test if r['arm']==a and r['part']==part and r['step']==t]
        assert len(z)==4
        denom=mean(x['A'] for x in z)
        assert denom>0
        return mean(x[y] for x in z)/denom
    keys=[('M',BLUE,'可重复响应 M / A',''),('H_bv',ORANGE,'用第 35 步预报','7 5'),
          ('H_bv_cr',TEAL,'加入前一步的正交分量','')]
    ts=list(range(36,49))
    series={(a,k):[ratio(a,t,'shape',k) for t in ts] for a in 'WR' for k,_,_,_ in keys}
    lo=min(-.25,math.floor(min(min(s) for s in series.values())*4)/4)
    hi=max(1.,math.ceil(max(max(s) for s in series.values())*4)/4)
    f=Drawing(1050,537,'去掉所有图像共同的类别偏移后，能预报多远？',
              '两条分支共用第 35 批，然后重抽后续。每臂 4 个独立评价起点。三条曲线均按当步的平均响应半平方 A 归一。')
    for pos,(_,color,label,dash) in zip((30,330,620),keys,strict=True):
        f.line(pos,107,pos+28,107,color,3,dash)
        f.text(pos+36,112,label,16,color,600)
    def y(v): return 419-235*(v-lo)/(hi-lo)
    for ix,a in enumerate('WR'):
        left=88+ix*504
        def x(t): return left+(t-36)*34
        f.text(left,156,NAMES[a],17,INK,600)
        for j in range(6):
            v=lo+(hi-lo)*j/5
            f.line(left,y(v),x(48),y(v))
            f.text(left-9,y(v)+5,f'{v*100:.0f}%',13,GRAY,400,'end')
        f.line(left,y(0),x(48),y(0),GRAY,1)
        for t in ts[::2]:
            f.text(x(t),443,str(t),14,GRAY,400,'middle')
        for k,c,_,dash in keys:
            pts=[(x(t),y(v)) for t,v in zip(ts,series[a,k],strict=True)]
            for p,q in zip(pts[:-1],pts[1:],strict=True):
                f.line(*p,*q,c,2.6,dash)
            for px,py in pts:
                f.point(px,py,c,3.1)
    f.text(30,481,'横轴为训练步。预测曲线度量相对零预报的改善 H / A，每个时距的系数分别在另外 4 个起点拟合。',15,GRAY)
    f.text(30,511,'这是追加探索。读出固定为 200 张图，图像均值在这组图片内扣除。不能把各时刻当成独立重复。',15,GRAY)
    f.save(path/'profile.svg')
