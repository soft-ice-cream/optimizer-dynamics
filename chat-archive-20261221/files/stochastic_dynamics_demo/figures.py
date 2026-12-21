"""Draw scientific figures from the two experiments, with a Chinese font."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parent
available = {f.name for f in font_manager.fontManager.ttflist}
font = next((s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                         "Source Han Sans SC", "PingFang SC") if s in available), "sans-serif")
mpl.rcParams.update({"font.family": font, "font.size": 11, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c1cbd4", "axes.labelcolor": "#2b3f54",
                     "text.color": "#172f45", "xtick.color": "#465b71",
                     "ytick.color": "#465b71", "xtick.major.size": 0, "ytick.major.size": 0})
blue, teal, amber, dark = "#3462ad", "#008373", "#c06323", "#172f45"


def read_csv(name):
    with (ROOT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def phase():
    rows = read_csv("denoising.csv")
    levels = sorted({float(r["sigma"]) for r in rows})
    def mse(data, model):
        return np.array([np.mean([float(r["mse"]) for r in rows if r["model"]==model
                                 and r["data"]==data and float(r["sigma"])==s]) for s in levels])
    f, (a,b) = plt.subplots(1, 2, figsize=(11.2, 4.35))
    f.subplots_adjust(left=.075, right=.975, bottom=.18, top=.75, wspace=.28)
    f.text(.037,.915,"保留相位差的收益取决于信号是否锁相", weight="bold", fontsize=17)
    f.text(.037,.825,"相对只调幅值的网络，均方误差降低的百分比  ·  3 个种子的测试均值  ·  每个实坐标独立加噪",fontsize=10.7)
    for ax,data,name in [(a,"locked","两谐波锁相"),(b,"independent","两相位独立")]:
        base = mse(data,"radial")
        ax.grid(axis="y", color="#e2e8f0")
        ax.axhline(0, color="#99a9bd",lw=1.1)
        ax.set_axisbelow(True)
        for mod,c,label,marker in [("plain",blue,"普通网络","s"),("resonant",teal,"保留相位差","o")]:
            gain = 100*(1-mse(data,mod)/base)
            ax.plot(levels,gain,c=c,lw=2.6,marker=marker,ms=6,label=label)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(levels,[f"{s:g}" for s in levels])
        ax.set_yticks([-10,0,10,20,30,40,50],["-10%","0%","10%","20%","30%","40%","50%"])
        ax.set_ylim(-10,65)
        ax.text(.02,.9,name,transform=ax.transAxes,weight="bold",fontsize=12.5)
        ax.set_xlabel("噪声标准差（对数轴）",labelpad=6)
    b.legend(loc="center left", frameon=False)
    f.savefig(ROOT/"phase.png",dpi=170, facecolor="white")
    plt.close(f)


def dynamics():
    results = json.loads((ROOT/"checks.json").read_text(encoding="utf8"))
    f,(a,b) = plt.subplots(1,2,figsize=(11.2,4.55))
    f.subplots_adjust(left=.075,right=.975,bottom=.19,top=.75,wspace=.29)
    for ax in (a,b):
        ax.grid(axis="y", color="#e2e8f0")
        ax.set_axisbelow(True)
    f.text(.037,.913,"越界风险与记忆容量取决于不同的统计量",weight="bold",fontsize=17)
    f.text(.037,.805,"A   动量训练中越过 4 倍初始能量的概率",fontsize=12)
    f.text(.55,.805,"B   单个振子预测最近两个输入的乘积",fontsize=12)
    x = np.linspace(.001,3,300)
    sd = np.sqrt(1.5*x)
    mu = -.25
    h = np.log(4.)
    p = ndtr((mu*x-h)/sd)
    hit = p + np.exp(2*mu*h/1.5)*ndtr((-mu*x-h)/sd)
    row = results["paths"][2]
    for y,key,c,label in [(hit,"hit",amber,"截至此时至少越界一次"),(p,"endpoint",blue,"此时处在界外")]:
        a.plot(x,100*y,color=c,lw=2.6,label=label)
        a.scatter(3,100*row[key],marker="o",c=c,s=50,edgecolor="white",zorder=4)
    a.set_xlabel("慢时间 s",labelpad=7)
    a.set_yticks([0,10,20,30,40],["0%","10%","20%","30%","40%"])
    a.set_ylim(0,50)
    a.legend(frameon=False, loc="upper left",fontsize=10)
    a.text(.97,.045,"圆点为离散模拟",ha="right",transform=a.transAxes,fontsize=10)
    r = np.linspace(0,1,300)
    vc = .8*(1.2**2-.25**2)/1.2
    b.plot(r,vc*vc*r*(1-r),lw=2.6,c=teal,label="理论决定系数")
    b.scatter([m["r"] for m in results["memory"]],[m["measured"] for m in results["memory"]],
              color=amber,s=60,edgecolor="white",zorder=4,label="模拟值")
    b.set_xlabel("门控方差 / 均方失稳阈值",labelpad=7)
    b.set_ylim(0,.255)
    b.legend(frameon=False,loc="lower center",fontsize=10)
    b.set_ylabel("决定系数 R²")
    f.savefig(ROOT/"dynamics.png",dpi=170, facecolor="white")
    plt.close(f)


if __name__ == "__main__":
    phase()
    dynamics()
