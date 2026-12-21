"""Plot exact variance ratios and the intermediate-pool scaling prediction."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.linalg import solve_discrete_lyapunov as solve
from pool_window import system,OUT
d=pd.concat([pd.read_csv(OUT/f'pool_{f}.csv')for f in ['exact','scaling']]).drop_duplicates(['K','p','start','eta'])
d=d[(d.start=='fixed')&(d.eta==.05)].sort_values(['K','p'])
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
    'text.color':'#17324d','xtick.color':'#38536d','ytick.color':'#38536d','axes.edgecolor':'#ccd5df',
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'font.size':10})
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.4))
fig.subplots_adjust(top=.72,bottom=.21,left=.058,right=.975,wspace=.19)
fig.text(.025,.905,'固定起点下，池长怎样改变 Kay 窗的方差收益？',size=17,weight='bold')
fig.text(.026,.827,'共享曲率 1.2    /    步长 0.05    /    动量 0.8    /    每轮 6 批    /    纵轴为 Kay 窗方差除以全窗均匀平均方差',color='#41627c')
for ax in [a,b]:
    ax.set_yscale('log');ax.set_xscale('log',base=2)
    ax.axhline(1,c='#334b63',ls='--',lw=1.15)
    ax.grid(axis='y',color='#dbe4ee',lw=.8)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n,p:f'{n:g}'))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n,p:f'{n:g}'))
a.set_title('A   固定池长与全窗口池化',loc='left',pad=10,fontweight='bold')
a.set_xticks([2,4,8,16,32,64,128,256]);a.set_ylim(.03,130);a.set_yticks([.05,.1,.5,1,5,10,50,100])
a.set_xlabel('平均窗口 K（轮）',labelpad=7)
dd=d[d.K<=256]
for cond,label,c in ((dd.p==1,'RR1','#13679a'),(dd.p==2,'Pool2','#008067'),(dd.p==dd.K,'PoolK','#be5324')):
    s=dd[cond]
    a.plot(s.K,s.ratio,marker='o',lw=2,ms=5,c=c,label=label)
a.legend(frameon=False,loc='upper left',ncol=1)
b.set_title('B   池长与窗口平方根之比',loc='left',pad=10,fontweight='bold')
b.set_ylim(.06,30);b.set_yticks([.1,.5,1,2,5,10,20]);b.set_xticks([.25,.5,1,2,4]);b.set_xlim(.22,4.4)
b.set_xlabel('池长 p / √K',labelpad=7)
F,u=system(.05,.8,1.2);z=np.array([1.,4.])
gamma=z@solve(F,np.outer(u,u))@z
c=np.sqrt(gamma/(.25**2*6))
x=np.geomspace(.23,4.35,100)
b.plot(x,(x/c)**2,ls=':',c='#263950',lw=2,label='渐近预测')
for i,(k,col,mk)in enumerate([(16,'#be5324','v'),(64,'#008067','x'),(256,'#13679a','o'),(4096,'#724292','+')]):
    s=d[(d.K==k)&(d.p>=.25*np.sqrt(k))&(d.p<=4*np.sqrt(k))]
    b.scatter(s.p/np.sqrt(k),s.ratio,marker=mk,color=col,s=[53,50,26,100][i],label=f'K={k}',zorder=3)
b.legend(frameon=False,loc='upper left',ncol=1)
b.annotate('极限交点约 0.812',(c,1),xytext=(1.1,.32),arrowprops=dict(arrowstyle='->',color='#425871'),color='#425871')
fig.text(.027,.04,'两轴为对数刻度。比值低于 1 表示 Kay 窗降方差。图 B 的极限要求 p 和 K 同时增长，曲线只适用于本图模型与起点。',color='#38536d',size=10)
fig.savefig(OUT/'pool_scaling.png',dpi=130,facecolor='white')
