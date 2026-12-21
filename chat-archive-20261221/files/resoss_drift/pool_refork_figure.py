"""Paired comparison of marginal and conditional empirical Jensen gaps."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pool_window import OUT

d = pd.read_csv(OUT/"pool_leak_refork.csv")
plt.rcParams.update({"font.family":["Microsoft YaHei", "DejaVu Sans"],
                     "axes.unicode_minus":False, "font.size":10, "text.color":"#142f45",
                     "ytick.color":"#466174","xtick.color":"#466174",
                     "axes.spines.top":False,"axes.spines.bottom":False,
                     "axes.spines.left":False,"axes.spines.right":False})
fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.6), sharey=True)
fig.subplots_adjust(left=.06, right=.98, top=.715, bottom=.20, wspace=.12)
fig.text(.025,.916,"同一批预测，按起点分组后，Kay 窗的优势还在吗？", size=16, weight="bold")
fig.text(.026,.837,"第 33–48 轮   /   每个划分 4 个窗口起点，每起点 16 条重排路径   /   纵轴为 Kay 与均匀平均的波动代价之比",color="#455f77")
for ax,(name,rate) in zip(axes,[("Digits",.006),("Diabetes",.003)]):
    part = d[(d.task==name)&(d.lr==rate)]
    y = part[["ratio_all","ratio_cond"]].to_numpy()
    assert len(y)==20
    ax.set_xlim(-.35, 1.35)
    ax.set_ylim(.62, 1.29)
    ax.set_yticks([.7,.8,.9,1,1.1,1.2])
    ax.tick_params(length=0,pad=8)
    ax.grid(axis="y",color="#e0e9ed")
    ax.set_axisbelow(True)
    ax.axhline(1,ls="--",lw=1.1,color="#29435d")
    ax.set_title(f"{name}    步长 {rate:g}",loc="left",pad=9,weight="bold",fontsize=12)
    ax.plot([0,1],y.T,color="#9aafbe",alpha=.65,lw=1,marker="o",ms=3)
    med = np.median(y,axis=0)
    ax.plot([0,1],med,color="#153f63",lw=2.5,zorder=4)
    for j, color in [(0,"#01766a"),(1,"#b84d24")]:
        ax.scatter([j], [med[j]],s=60, color=color,zorder=5)
        ax.text(j+(-.06 if j==0 else .06),med[j],f"{med[j]:.3f}",
                color=color,ha="right" if j==0 else "left",va="center",weight="bold",size=11)
    ax.set_xticks([0,1],[f"{label}（{v}/20）" for label, v in zip(("合并起点","起点内计算"), (y<1).sum(0))])
    print(name, y.min(), y.max())
    assert y.min()>.62 and y.max()<1.29
fig.text(.025,.059,"每条细线连接同一划分的两种统计结果，粗线连接中位数。低于 1 表示 Kay 降低波动，括号内为这样的划分数。",color="#455f77",size=10)
fig.savefig(OUT/"pool_refork.png",dpi=135,facecolor="white")
