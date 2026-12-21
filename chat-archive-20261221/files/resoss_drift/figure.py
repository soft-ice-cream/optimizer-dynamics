"""Differences at the six individual test prefixes. Uses only the saved summaries."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent/'out'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
  'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
  'axes.edgecolor':'#BAC5D1','text.color':'#15334d','xtick.color':'#395970','ytick.color':'#395970'})
import json
secondary=set(json.loads((P/'boundary_choice.json').read_text()).values())!={.003}
tables=('pilot','boundary') if secondary else ('pilot',)
read=lambda t:pd.concat([pd.read_csv(P/f'{p}_{t}.csv')for p in tables])
diff,sm=read('diffs'),read('summary')
fig,(ax,bx)=plt.subplots(1,2,figsize=(12.3,5.6))
fig.subplots_adjust(left=.075,right=.98,wspace=.23,top=.735,bottom=.205)
fig.text(.03,.91,'降低学习率后，重排的优势能否保持？',weight='bold',fontsize=18)
fig.text(.03,.835,'CIFAR-10 子集   /   GroupNorm ResNet-18   /   6 个独立训练起点，每种抽样每个起点续训 4 条路径',
         color='#405E74')
tags=['fixed','tuned']+(['boundary'] if secondary else [])
def show_rates(file):
    d=json.loads((P/file).read_text())
    return str(d['rr']) if d['rr']==d['iid'] else f"{d['rr']} / {d['iid']}"
label=['固定步长\n0.01','原网格选中\n'+show_rates('cifar_choice.json')]
if secondary:label.append('补充网格选中\n'+show_rates('boundary_choice.json'))
for ax,col,scale,title in [(ax,'acc',100,'A   准确率差（百分点），高于零有利于 RR'),
                           (bx,'risk',1,'B   测试交叉熵差，低于零有利于 RR')]:
    ax.set_title(title,loc='left',fontweight='bold',fontsize=12.5,pad=14)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e0e7ed',lw=.75)
    ax.axhline(0,ls='--',lw=1,c='#324b5e')
    ax.tick_params(length=0,pad=6)
    ax.set_xlim(-.48,len(tags)-.48)
    ax.set_xticks(range(len(tags)),label)
    for j,tag in enumerate(tags):
        p=diff[(diff.setting==tag)&(diff.metric==col)].sort_values('r')
        assert len(p)==6
        y=p.delta.values*scale
        stats=sm[(sm.setting==tag)&(sm.metric==col)].iloc[0]
        a,b,mu=scale*stats.lo,scale*stats.hi,scale*stats.delta
        c='#1869a0' if j==0 else '#007668' if j==1 else '#a05316'
        ax.scatter(j+np.linspace(-.27,-.03,6),y,s=32,color=c,alpha=.62,ec='white',lw=.65)
        ax.errorbar(j+.1,mu,yerr=[[mu-a],[b-mu]],marker='D',color=c,lw=1.65,capsize=4,ms=6)
        ax.text(j+.19,mu,format(mu,'+.3f'),ha='left',va='center',color=c,fontsize=9.1,weight='bold',
                bbox=dict(fc='white',ec='none',pad=1))
    ax.margins(y=.13)
fig.text(.032,.044,'差值均为随机重排 RR 减独立抽批 IID。圆点为每个起点的差，菱形为均值，线段为重抽起点的描述性 95% 区间。',fontsize=10,color='#436077')
fig.savefig(P/'pilot.png',dpi=145,facecolor='white')
