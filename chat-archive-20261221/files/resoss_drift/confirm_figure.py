"""Show the six starting states separately, without treating branches as replicates."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent/"out"/"confirm"
d=pd.read_csv(root/"seeds.csv")
s=pd.read_csv(root/"summary.csv").set_index("key")
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,
    "text.color":"#172f48","font.size":10,"xtick.color":"#455d72","ytick.color":"#31495e",
    **{"axes.spines."+side:False for side in ("left","bottom","right","top")}})
fig,axes=plt.subplots(1,2,figsize=(12.4,5.0))
fig.subplots_adjust(top=.71,left=.075,right=.972,bottom=.24,wspace=.30)
fig.text(.025,.898,"六个新初始化下，Kay 窗对预测波动的影响",size=17,weight="bold")
fig.text(.026,.804,"窄版 GroupNorm ResNet-18    /    验证集交叉熵    /    横轴为 Kay 与均匀平均的波动代价之比，低于 1 表示 Kay 占优",size=10,color="#425b72")
for i,(ax,keys,names,title) in enumerate(zip(axes,[["A1","A2","A16"],["within","between","all"]],
        [["RR1","Pool2","Pool16"],["组内","组间","合并"]],
        ["A   清零初速，步长 0.0001","B   保留历史，步长 0.001"])):
    ax.set_title(title,loc="left",weight="bold",pad=12,fontsize=12)
    ax.axvline(1.,ls="--",color="#526b80",lw=1)
    ax.set_yticks([2,1,0],names)
    ax.grid(axis="x",lw=.7,color="#dce5ec")
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.set_ylim(-.52,2.41)
    for key,y in zip(keys,[2,1,0]):
        v=s.loc[key]
        ax.scatter(d[key], y+np.linspace(.06,.30,len(d)),s=24,alpha=.82,color="#6290a9",edgecolor="white",linewidths=.4)
        ax.plot([v.lower,v.upper],[y-.11]*2,color="#153e60",lw=2.6,solid_capstyle="round")
        ax.scatter([v.estimate],[y-.11],s=55,color="#153e60",zorder=4)
        if i==0:
            ax.scatter([v.target],[y-.11],s=88,color="#be5023",marker="|",lw=2.5,zorder=5)
        ax.text(v.estimate,y-.36,f"{v.estimate:.3f}",ha="center",va="center",fontsize=9.5,weight="bold")
    ax.margins(x=.115)
    if i==1:
        ax.set_xlim(min(ax.get_xlim()[0],.98),max(ax.get_xlim()[1],1.06))
    ax.xaxis.set_major_locator(plt.MaxNLocator(6))
fig.text(.025,.087,"浅色点为六个独立种子。深色点与线段为几何均值和基于对数比的双侧 95% t 区间。橙色刻线为 A 组极限预测。两图横轴范围不同。",color="#435d72")
fig.savefig(root/"confirm.png",dpi=140,facecolor="white")
