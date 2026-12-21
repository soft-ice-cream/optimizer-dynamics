"""Produce a static comparison for the four questions in the memo."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import PercentFormatter
import numpy as np

root=Path(__file__).resolve().parent
def data(name,**filters):
    with (root/(name+'.csv')).open(encoding='utf8') as fp:
        rows=list(csv.DictReader(fp))
    return [r for r in rows if all(r[k]==str(v) for k,v in filters.items())]
def values(name,key,**filters):return np.array([float(r[key]) for r in data(name,**filters)])

font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    fm.fontManager.addfont(str(font))
    plt.rcParams['font.family']=fm.FontProperties(fname=str(font)).get_name()
else:
    plt.rcParams['font.family']=['Noto Sans CJK SC','sans-serif']
ink,teal,rust,blue,slate='#152D43','#007C77','#C85725','#3F6695','#668095'
plt.rcParams.update({'font.size':11,'axes.unicode_minus':False,
 'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink})
fig,axes=plt.subplots(2,2,figsize=(13.4,8.8))
fig.subplots_adjust(top=.801,left=.103,right=.955,bottom=.13,hspace=.78,wspace=.32)
fig.text(.043,.934,'ResOSS 2.0   /   哪一部分真正降低了误差？',size=21,weight='bold')
fig.text(.044,.884,'前三图为二倍频缺失预测，末图为基频缺失的独立补充试验。图中数值均来自合成记录。',size=11.5,color=slate)
def init(ax,title,dim="y"):
    ax.spines[:].set_visible(False)
    ax.grid(axis=dim,color='#DFE6EC',lw=.8)
    ax.set_axisbelow(True)
    ax.set_title(title,fontsize=13.6,loc='left',pad=15,weight='bold',color=ink)
    ax.tick_params(length=0,pad=7)
def note(ax,txt):
    ax.text(0,-.255,txt,transform=ax.transAxes,size=10.4,color=slate)
def bars(ax,labels,ys,colors,fmt):
    ax.barh(np.arange(len(ys)),ys,color=colors,height=.55)
    ax.set_yticks(np.arange(len(ys)),labels)
    ax.invert_yaxis()
    ax.set_xlim(0,max(ys)*1.22)
    for j,(y,c) in enumerate(zip(ys,colors)):
        ax.text(y+.018*max(ys),j,fmt.format(y),va='center',size=11.3,color=ink)
ax=axes[0,0]
init(ax,'A   六档门已取得总误差降幅的 95.3%','x')
r=data('balanced',band=2,h=0,carrier='estimated')[0]
bars(ax,['关闭校正','固定比例','六档门','神经风险门'],[float(r[k]) for k in ['off','fixed','six','risk']],
     ['#AABBC9',slate,blue,teal],'{:.4f}')
ax.set_xticks([0,.1,.2,.3,.4,.5])
note(ax,'平衡 MSE，越低越好。所有门都使用相同的两个候选。')
ax=axes[0,1]
init(ax,'B   突发失锁时，长遮挡下的优势消失')
ax.axhline(0,color=ink,lw=.9)
for carrier,c,label,up in [('estimated',teal,'从历史估频',False),('true',rust,'给定真频率',True)]:
    y=(values('subgroups','risk_off',band=2,carrier=carrier,group='break')[1:]-1)*100
    ax.plot([0,1,2],y,'o-',lw=2.4,color=c,label=label)
    for i,d in enumerate(y):
        ax.text(i,d+(1.8 if up else (-4.2 if i==2 else -2.7)),f'{d:+.1f}%',ha='center',size=10.5,color=c)
ax.legend(frameon=False,loc='upper left',fontsize=10)
ax.set_ylim(-16.8,16.8)
ax.set_xlim(-.25,2.25)
ax.set_xticks([0,1,2],['遮挡 16 点','64 点','128 点'])
ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
note(ax,'风险门相对同条件关闭校正的 MSE 变化，负值表示改善。')
ax=axes[1,0]
init(ax,'C   强漂移下，更换估频器的影响更大','x')
r=data('drift_gaps',band=2,h=0,drift=.005,method='risk')[0]
s=data('drift_gaps',band=2,h=0,drift=.005,method='six')[0]
bars(ax,['固定估频','补偿＋六档','补偿＋神经','给定载波'],[float(r['fixed']),float(s['adapt']),float(r['adapt']),float(r['oracle'])],
     [rust,blue,teal,slate],'{:.4f}')
ax.set_xticks([0,.25,.5,.75,1,1.25])
note(ax,'平衡 MSE。漂移量 +0.005 周/点，给定载波仅作诊断。')
ax=axes[1,1]
init(ax,'D   半角修正对长遮挡更有帮助')
for i,(tag,c,lb) in enumerate([('root_gate_unchanged',blue,'沿用原门'),('root_recalibrated',teal,'重新校准')]):
    y=(1-values('reverse','vs_orig',method=tag)[1:])*100
    xx=np.arange(3)+(.17 if i else -.17)
    ax.bar(xx,y,width=.30,label=lb,color=c)
    for x,d in zip(xx,y):ax.text(x,d+.14,f'{d:.2f}%',ha='center',color=c,fontsize=10.4)
ax.legend(loc='upper left',frameon=False,fontsize=10)
ax.set_ylim(0,5.7)
ax.set_xticks([0,1,2],['遮挡 16 点','64 点','128 点'])
ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
note(ax,'相对原几何公式＋六档门的平衡 MSE 降幅，越高越好。')
fig.savefig(root/'findings.png',dpi=145)
plt.close(fig)
