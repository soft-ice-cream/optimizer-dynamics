"""Static scientific figure. Requires a Chinese system font and Matplotlib."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np
root=Path(__file__).resolve().parent
with (root/'runs'/'quantized.csv').open(newline="",encoding="utf8") as f:
    data=list(csv.DictReader(f))
available={f.name for f in font_manager.fontManager.ttflist}
font=next((s for s in ("Microsoft YaHei","Noto Sans CJK SC","PingFang SC","SimHei") if s in available),"sans-serif")
ink="#152f45"
mpl.rcParams.update({"font.family":font, "font.size":11, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.edgecolor":"#c9d4dd",
                     "axes.labelcolor":"#314861","text.color":ink,"xtick.color":"#43566a",
                     "ytick.color":"#43566a","xtick.major.size":0, "ytick.major.size":0})
f,axs=plt.subplots(1,2,figsize=(11.3,4.9))
f.subplots_adjust(left=.074,right=.934,top=.69,bottom=.2,wspace=.35)
f.text(.036,.912,"每步校正隐状态，避免量化误差在长序列中累积",fontsize=18,weight="bold")
f.text(.036,.818,"第 512 步准确率取决于低精度下的纠错能力。每种任务使用 10 组独立训练，每组测试 1,024 条序列。",fontsize=11)
lens=(32,64,128,256,512)
for ax,task,title in zip(axs,["swaps","full"],["单次交换或不动（11 种操作）","任意排列（120 种操作）"]):
    ax.set_title(title,loc="left",fontsize=12,weight="bold",pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dfe7ec")
    ax.set_xlim(-.12,4.07)
    ax.set_xticks(range(5),lens)
    ax.set_yticks([0,25,50,75,100],[str(n)+"%" for n in [0,25,50,75,100]])
    ax.set_ylim(-4,107)
    ax.set_xlabel("操作步数",labelpad=6)
    for mode,bits,color,marker,lab in [("soft",4,"#007e68","o","逐步纠错，4 位"),
                                      ("norm",6,"#3867b1","s","仅归一化，6 位"),
                                      ("norm",4,"#c45b26","D","仅归一化，4 位")]:
        matched=[r for r in data if r["task"]==task and int(r["bits"])==bits and r["mode"]==mode]
        assert len(matched)==10
        ys=np.array([[int(r[f'final_{n}'])/int(r["ntest"])*100 for n in lens] for r in matched])
        y=ys.mean(axis=0)
        if mode=="norm":
            ax.fill_between(range(5),ys.min(0),ys.max(0),color=color,alpha=.11,linewidth=0)
        ax.plot(range(5),y,color=color,lw=2.5,marker=marker,ms=5,label=lab,zorder=5 if mode=="soft" else 3)
        ax.annotate(f"{y[-1]:.1f}%" if y[-1]<99.95 else "100%",(4,y[-1]),
                    xytext=(8,0),textcoords="offset points",va="center",fontsize=10,color=color,weight="bold")
axs[0].set_ylabel("完整状态准确率",labelpad=6)
axs[0].legend(loc="center right",bbox_to_anchor=(1,.42),frameon=False,fontsize=9.4)
f.text(.037,.035,"阴影为种子间范围。仅转移矩阵做权重量化，状态向量与计算保留较高精度。8 位时，两种方法均达到 100%。",fontsize=9.7,color="#40566d")
f.savefig(root/"results.png",dpi=160,facecolor="white")
