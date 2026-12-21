"""Two evaluation levels. Run after training."""
from experiment import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
fonts={f.name for f in font_manager.fontManager.ttflist}
font=next(f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC','DejaVu Sans'] if f in fonts)
ink='#122f43';label='#42596b';axis='#d5e0e8'
colors=['#006f71','#ac5024']
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':10,'axes.labelcolor':label,
   'xtick.color':label,'ytick.color':label,'text.color':ink,'axes.titlecolor':ink})
fig=plt.figure(figsize=(13,6.25),facecolor='white')
fig.text(.042,.923,'同样的计算预算，梯度估计和预测误差分别改善了多少？',size=19,weight='bold')
fig.text(.042,.853,'左图固定网络参数，每种方法独立重复 40 次。右图从头训练全部参数，每种方法使用 8 个初始化，每次 3 秒 CPU 预算。',size=11,color=label)
for i,title in enumerate(['标准','压力']):
    fig.text(.045+.077*i,.783,'●  '+title,color=colors[i],weight='bold')
def panel(x,w,name):
    ax=fig.add_axes([x,.225,w,.435])
    ax.set_title(name,loc='left',fontsize=12,pad=20,weight='bold')
    ax.set_axisbelow(True)
    ax.spines[['left','top','right']].set_visible(False)
    ax.spines['bottom'].set_color(axis)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='x',color=axis,alpha=.5)
    return ax
a=panel(.143,.318,'01    估计一次平均梯度的误差 × 耗时')
b=panel(.633,.329,'02    其他方法 MSE 减两层共振平均 MSE')
def markers(ax,y,x,lo,hi,j):
    ax.errorbar(x,y+(.13 if j==0 else -.13),xerr=[[max(x-lo,0)],[max(hi-x,0)]],marker='o',ms=4.3,
                lw=1.7,color=colors[j],capsize=2.3)
a.axvline(1,ls='--',color=label,lw=1)
b.axvline(0,ls='--',color=label,lw=1)
left=['avg','d3','d8','mc8_match','true','orbit']
right=['raw','step','orbit','d3','only']
for j in (0,1):
    for i,m in enumerate(left):
        r=next(v for v in load('repeat') if int(v['stress'])==j and v['method']==m)
        markers(a,len(left)-1-i,*[float(r[k]) for k in ('ratio','lo','hi')],j)
    for i,m in enumerate(right):
        r=next(v for v in load('training') if int(v['test'])==j and v['method']==m and v['tag']=='wall')
        markers(b,len(right)-1-i,*[float(r[k])*1000 for k in ('diff_to_avg','lo','hi')],j)
a.set_yticks(range(len(left)),['单层轨道校正','真实历史 + 廉价未来','8 步随机积分配对','8 子步确定积分','3 子步确定积分','两层共振平均'])
b.set_yticks(range(len(right)),['仅廉价平均模型','3 子步确定积分','单层轨道校正','原逐周期方法','普通监督'])
a.set_xlim(.2,1.59);a.set_ylim(-.5,len(left)-.5)
b.set_ylim(-.5,len(right)-.5)
a.set_xlabel('相对原逐周期方法的比值，越小越好',labelpad=12)
b.set_xlabel(r'差值（$\times 10^{-3}$），正值有利于两层共振平均',labelpad=12)
fig.text(.042,.046,'横线为描述性 95% 区间。左图按整次重复重采样，耗时中位数固定。右图按训练种子配对，压力组为标准训练后的迁移测试。',size=10,color=label)
fig.savefig(OUT/'overview.png',dpi=145)
