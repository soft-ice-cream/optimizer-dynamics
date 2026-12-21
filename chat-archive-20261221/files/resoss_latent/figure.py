"""Visual summary of two separate diagnostics. Units and uncertainty differ by panel."""
from system6 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,
                     'text.color':'#162D43','axes.labelcolor':'#162D43',
                     'xtick.color':'#465965','ytick.color':'#162D43'})
fig,(l,r)=plt.subplots(1,2,figsize=(13.8,5.8),dpi=155)
fig.subplots_adjust(left=.101,right=.972,top=.72,bottom=.22,wspace=.40)
fig.text(.033,.91,'压缩振动状态时，哪些相位必须保留？',size=21,weight='bold')
fig.text(.034,.845,'六模态仿真   /   左图检验约化转移，右图检验预测算法。两项实验采用独立样本。',size=11,color='#455D70')
pal=['#697F9F','#007D6F','#AB5013']
for ax in (l,r):
    for s in ax.spines.values():s.set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.grid(axis='x',color='#E3EAF0',linewidth=.8,zorder=-10)
    ax.axvline(0,color='#6C8297',lw=1.1,zorder=0)
    ax.set_axisbelow(True)
def legend(ax,labels,colors):
    ax.legend([Line2D([],[],marker='o',ls='',color=c,ms=7)for c in colors],labels,
              bbox_to_anchor=(-.02,1.007),loc='lower left',ncols=len(labels),
              borderaxespad=0,handlelength=1,handletextpad=.25,columnspacing=.9,frameon=False,fontsize=10)
def dot(ax,x,lo,hi,y,color):
    ax.hlines(y,lo,hi,color=color,lw=2)
    ax.scatter(x,y,s=48,c=color,edgecolors='white',linewidths=.7,zorder=5)
l.set_title('A    逐步打乱舍弃的相位，三步后相差多少',loc='left',fontsize=13,weight='bold',pad=31)
legend(l,['只留作用量','再留第一个角','同时留两个角'],pal)
cases=['one','two','fastgap','off','null']
for a in read('many_means'):
    if a['metric']!='rbf_error2' or a['keep']=='last':continue
    q=['actions','first','both'].index(a['keep'])
    y=4-cases.index(a['case'])+.210*(1-q)
    dot(l,*[float(a[k])*1000 for k in ('mean','low','high')],y,pal[q])
l.set(yticks=range(4,-1,-1),yticklabels=['单共振','双共振','分离较弱','离共振','无耦合'],
      xlim=(-2.6,28.4),ylim=(-.45,4.45),xticks=range(0,26,5))
l.set_xlabel('未来作用量分布的核距离平方 × 1000，越小越好',labelpad=11)
r.set_title('B    加入交换方向约束，能再降多少误差',loc='left',fontsize=13,weight='bold',pad=31)
legend(r,['对比普通监督','对比只限制相关模态的监督'],pal[1:])
ticks=[(str(n),str(k))for n in (64,256,1024)for k in (1,3)]
for a in read('adapt_main'):
    if a['method']!='balance' or a['compare']not in ['free','support']:continue
    j=int(a['compare']=='support')
    y=5-ticks.index((a['n'],a['lag']))+.125*(1-2*j)
    vals=[float(a[k])*100/float(a['other']) for k in ('gain','low','high')]
    dot(r,*vals,y,pal[j+1])
    r.text(vals[2]+.18,y,f'{vals[0]:.2f}%',ha='left',va='center',color=pal[j+1],fontsize=9)
r.set(yticks=range(5,-1,-1),yticklabels=[n+' 条 · '+k+' 步'for n,k in ticks],
      xlim=(-.7,9.2),xticks=[0,2,4,6,8],ylim=(-.51,5.51))
r.set_xlabel('测试均方误差降幅（%），越大越好',labelpad=11)
fig.text(.035,.064,'横线为逐项 95% 区间。左图按 20 批计算，无偏估计可略小于零。右图按 24 轮计算，差值及区间除以对照均值。',size=10,color='#455D70')
fig.text(.035,.021,'右图为无、单、双共振等权结果。多重检验结论见报告，交换比例失配的压力测试另列。',size=10,color='#455D70')
fig.savefig(OUT/'summary.png',facecolor='white')
