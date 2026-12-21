"""Figures from paired, archived measurements."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parent
O=R/'results'
fonts=[f.name for f in font_manager.fontManager.ttflist]
plt.rcParams.update({'font.family':next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','Heiti SC') if f in fonts),'DejaVu Sans'),
   'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
   'axes.spines.bottom':False,'axes.labelcolor':'#30435b','text.color':'#102e42','xtick.color':'#435d6b',
   'ytick.color':'#243e4d','axes.titleweight':'bold','font.size':11,'figure.facecolor':'#f5f8f9',
   'axes.facecolor':'#f5f8f9','savefig.facecolor':'#f5f8f9'})
NAVY='#123b58';GREEN='#008176';GRAY='#778b9a';RED='#ae4c26';GOLD='#c58a33'
def read(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def heading(fig,title,sub):
    fig.text(.05,.918,title,fontsize=19,color=NAVY,weight='bold')
    fig.text(.05,.858,sub,color='#456273',fontsize=11)
def panel(fig,rect,title):
    a=fig.add_axes(rect)
    a.set_title(title,fontsize=13,pad=19,loc='left')
    a.grid(axis='x',color='#ccd7da',alpha=.75,linewidth=.85)
    a.tick_params(length=0,pad=8)
    a.set_axisbelow(True)
    return a
def overview():
    data=read(O/'training_main_summary.csv')
    stats={r['method']:r for r in data if r['tag']=='test' and r['arch']=='affine' and r['n']=='256'}
    var={r['kind']:r for r in read(R/'audit_math'/'variance.csv') if r['model']=='affine_00256_00_plain' and r['n']=='192'}
    fig=plt.figure(figsize=(13,6.85))
    heading(fig,'训练噪声降得很多，强方法的预测误差却接近','同一类 GRU   /   256 条训练轨迹   /   右图平均 24 个训练块，每块使用相同的 16,384 条独立测试轨迹')
    a=panel(fig,[.144,.24,.30,.495],'A   条件梯度方差迹  ·  对数刻度')
    names=['plain','clock','cv','cart','orbit','step','three','four']
    labels=['普通训练','时钟与测噪','冻结作用量','线性白化','平均轨道','逐周期平均','原方程 3 步','原方程 4 步']
    colors=[GRAY,GRAY,GREEN,GRAY,GREEN,GREEN,NAVY,RED]
    x=[float(var[name]['within']) for name in names];y=np.arange(len(x))[::-1]
    a.set_xscale('log');a.set_xlim(.010,28.)
    a.set_xticks([.01,.1,1,10],['0.01','0.1','1','10'])
    a.set_yticks(y,labels);a.set_ylim(-.5,len(x)-.5);a.set_xlabel('同一起点重采样未来激励，越小越好',labelpad=12)
    for i,j,c in zip(x,y,colors):
        a.plot([.01,i],[j,j],color=c,lw=2,alpha=.38)
        a.scatter(i,j,s=48,color=c,zorder=3)
        a.text(1.18*i,j,f'{i:.4f}',va='center',color=c,fontsize=10)
    b=panel(fig,[.64,.24,.285,.495],'B   相对普通训练的测试 MSE 降幅')
    names=['marg','cross','twice','clock','cv','cart','orbit','fullstep']
    labs=['只校正边缘矩','只校正联合矩','两条独立未来','时钟与测噪','冻结作用量','线性白化','平均轨道','原方程 8 步']
    b.set_yticks(y,labs);b.set_ylim(a.get_ylim());b.set_xlim(0,6.5)
    b.set_xticks([0,1,2,3,4,5],['0','1%','2%','3%','4%','5%'])
    b.set_xlabel('每条线为配对误差差值区间除以基准均值',labelpad=12,fontsize=10)
    for name,j in zip(names,y):
        row=stats[name];v=float(row['percent'])
        c=GREEN if name in ('cv','orbit') else NAVY if name=='fullstep' else GRAY
        lo,hi=[100*float(row[key])/float(stats['plain']['mse']) for key in ('lo','hi')]
        b.plot([lo,hi],[j,j],color=c,lw=2)
        b.scatter(v,j,s=45,color=c,zorder=3)
        b.text(hi+.13,j,f'{v:.2f}%',va='center',color=c,fontsize=10)
    fig.text(.05,.061,'左图固定普通训练后的权重，使用 192 个新训练起点，每个起点 64 条未来。右图的区间计入训练块和测试轨迹两种波动。',fontsize=10,color=GRAY)
    fig.savefig(R/'训练与精度.png',dpi=155);plt.close(fig)
def audio():
    rows=read(O/'paired.csv')
    tags=['sol2','hann2','blind2','sol3','sol4','electronic2','synthetic2','revisited2','vibrato2']
    labels=['TinySOL 二阶','更换 Hann 窗','历史盲估音高','三阶迁移','四阶迁移','NSynth 电子','NSynth 合成','声学旧乐器','颤音小样本']
    fig=plt.figure(figsize=(13.5,7.2))
    heading(fig,'保留联合相位有价值，读出的选择取决于音源','横坐标为主模型相对对照的误差降幅。正值表示主模型更准，负值表示对照更准。')
    for i,(ref,title,lim) in enumerate([('factor_proj','A   对比两路分别外推后再组合',(-8,40)),('blend','B   对比直接学习相同候选的混合权重',(-22,25))]):
        a=panel(fig,[.16+.432*i,.2,.349,.555],title)
        a.set_xlim(lim);a.axvline(0,color=NAVY,alpha=.55,linewidth=1.)
        a.set_yticks(np.arange(len(tags))[::-1],labels if not i else ['']*len(tags))
        a.set_ylim(-.7,len(tags)-.3)
        a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}%'))
        for t,j in zip(tags,np.arange(len(tags))[::-1]):
            row=next(r for r in rows if r['dataset']==t and r['method']=='proj' and r['ref_method']==ref)
            x,lo,hi=[float(row[k]) for k in ('pct','pct_lo','pct_hi')]
            c=(GREEN if x>=0 else RED) if (lo*hi>0) else GRAY
            a.plot([lo,hi],[j,j],lw=2.5,color=c,alpha=.8)
            a.scatter(x,j,s=55,zorder=3,color=c)
            a.text(hi+.8,j,f'{x:+.1f}%',color=c,fontsize=10,va='center')
    fig.text(.05,.078,'线段为乐器或来源组配对重抽样 20,000 次的 95% 区间。灰色表示区间含零。同一库的前端和谐波变化复用录音，不能合并计算胜率。',fontsize=10,color=GRAY)
    fig.savefig(R/'慢角对照.png',dpi=155);plt.close(fig)
def replication():
    data=read(O/'replica_summary.csv')
    fig=plt.figure(figsize=(13.45,6.9))
    heading(fig,'独立复验里，训练预算改变了样本量比较的结论',
            '横轴为普通训练 MSE 减去 1,024 条平均轨道校正训练 MSE。正值表示校正训练更准。每个点汇总 12 个独立训练块。')
    names=['plain_1024','plain_2048','plain_4096','plain_8192','long_8192']
    labels=['1,024 条   ·   512 步','2,048 条   ·   512 步','4,096 条   ·   512 步','8,192 条   ·   512 步','8,192 条   ·   4,096 步']
    for i,(tag,title,lim,ticks) in enumerate([
            ('test','A   标准工况   /   32,768 条测试轨迹',(-.003,.028),[0,.005,.010,.015,.020,.025]),
            ('stress','B   压力工况   /   16,384 条测试轨迹',(-.007,.052),[0,.01,.02,.03,.04,.05])]):
        a=panel(fig,[.189+.408*i,.235,.357,.504],title)
        a.set_xlim(lim);a.set_ylim(-.68,4.68);a.axvline(0,color=NAVY,lw=1,alpha=.75)
        a.axhline(.5,color=GRAY,lw=.8,alpha=.55,ls='--')
        a.set_yticks(range(4,-1,-1),labels if not i else ['']*5)
        a.set_xticks(ticks,['0' if v==0 else f'{v:.3f}' for v in ticks])
        a.tick_params(axis='x',labelsize=10)
        for name,j in zip(names,range(4,-1,-1)):
            row=next(r for r in data if r['tag']==tag and r['model']==name)
            x,lo,hi=[float(row[k]) for k in ('gain','lo','hi')]
            c=GRAY if j==0 else GREEN if j==1 else NAVY
            a.plot([lo,hi],[j,j],lw=2.5,color=c,alpha=.9)
            a.scatter(x,j,s=61,zorder=3,color=c)
            a.text(hi+.023*(lim[1]-lim[0]),j,f'{x:+.5f}',color=c,va='center',fontsize=10)
    fig.text(.05,.094,'校正方法固定为 512 次更新。虚线上方的普通训练也做 512 次更新，最下行增加到 4,096 次。每次更新使用 128 条轨迹。',fontsize=10,color=NAVY)
    fig.text(.05,.05,'线段为计入训练块和测试轨迹波动的近似 95% 配对区间。最下行区间含零，无法据此断言两者等效。',fontsize=10,color=GRAY)
    fig.savefig(R/'独立复验.png',dpi=155);plt.close(fig)
if __name__=='__main__':overview();audio();replication()
