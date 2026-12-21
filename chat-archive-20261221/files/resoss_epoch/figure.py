"""Draw the mechanism figure from printed CSV aggregates. Requires a CJK font."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent/'out'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'text.color':'#193149','axes.labelcolor':'#193149',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#c3cdd6','font.size':11})
ct=['#2364a5','#b95416','#007764']
names=['Digits','Wisconsin','Diabetes']
fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.8))
fig.subplots_adjust(left=.06,right=.975,top=.73,bottom=.20,wspace=.26)
fig.text(.028,.922,'重排训练中，降低预测方差还能减少多少测试损失？',fontsize=18,weight='bold')
fig.text(.029,.854,'相同训练起点和批次路径    /    每个任务 8 个起点，每个起点 64 条分支    /    最后 16 轮',fontsize=11,color='#495e73')
for ax in (a,b):
    ax.tick_params(length=0,pad=7,colors='#385067')
    ax.grid(axis='y',color='#e1e7eb',lw=.8)
    ax.set_axisbelow(True)
d=pd.read_csv(P/'interventions.csv')
d=d[d.K==16].set_index('task')
a.set_title('A   抛物线加权与均匀平均的方差比',loc='left',fontweight='bold',pad=14,fontsize=13)
a.set_xticks(range(4),['共同曲率\n线性模型','逐样本曲率\n线性模型','真实网络\n前四模态','真实网络\n测试预测'])
a.set_ylim(0,1.26)
a.set_yticks([0,.25,.5,.75,1,1.25],['0','0.25','0.50','0.75','1.00','1.25'])
a.axhline(1,c='#44596b',linestyle=(0,(5,4)),lw=1.1)
a.set_xlim(-.53,3.53)
for j,(n,c) in enumerate(zip(names,ct)):
    v=d.loc[n,['linear','centered','modal','predvar']].to_numpy(dtype=float)
    rect=a.bar(np.arange(4)+.245*(j-1),v,width=.22,color=c,label=n)
    for k,(r,val) in enumerate(zip(rect,v)):
        a.text(r.get_x()+r.get_width()/2,val+.023,f'{val:.2f}',ha='center',va='bottom',
               color=c,fontsize=8.5,weight='bold',bbox=dict(pad=.1,fc='white',ec='none'))
fig.legend(*a.get_legend_handles_labels(),loc='center right',bbox_to_anchor=(.978,.868),
           ncol=3,frameon=False,handlelength=1,handletextpad=.45,columnspacing=1.2)
b.set_title('B   分支间波动占测试损失的比例',loc='left',fontweight='bold',pad=14,fontsize=13)
u=pd.read_csv(P/'endpoint.csv'); u=u[(u.sampler=='rr')&(u.epoch==48)].set_index('task')
v=pd.read_csv(P/'budget.csv');v=v[(v.sampler=='rr')&(v.method=='mean')].set_index('task')
b.set_xlim(-.38,1.38);b.set_ylim(.00028,1.75)
b.set_yscale('log')
b.set_yticks([.001,.01,.1,1],['0.001%','0.01%','0.1%','1%'])
b.minorticks_off()
b.set_xticks([0,1],['第 48 轮末步','末 16 轮均匀平均'])
for j,(n,c) in enumerate(zip(names,ct)):
    vals=[u.loc[n,'gap_pct'],v.loc[n,'gap_pct']]
    b.plot([0,1],vals,lw=2.2,color=c,marker='o',ms=7,mec='white',mew=1.1)
    for k,num in enumerate(vals):
        b.annotate(f'{num:.3g}%',(k,num),xytext=((1 if k else -1)*10,
                   [0,7,-7][j] if not k else 0),textcoords='offset points',
                   ha='left' if k else 'right',va='center',color=c,weight='bold',fontsize=10)
fig.text(.028,.035,'A   低于 1 表示抛物线加权降低方差。前三组使用同一模态度量。',fontsize=9.6,color='#425b71')
fig.text(.545,.035,'B   对数刻度。波动代价为平均损失减去平均预测的损失。',fontsize=9.6,color='#425b71')
fig.savefig(P/'summary.png',dpi=155,facecolor='white')
