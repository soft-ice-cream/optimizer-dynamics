"""Replot the measured trajectories. Requires matplotlib and numpy."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from audit import BASE,SEEDS
cn=next((n for n in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if n in {f.name for f in font_manager.fontManager.ttflist}),None)
if cn:
    plt.rcParams.update({'font.family':cn,'axes.unicode_minus':False})
txt=lambda a,b:a if cn else b
def read(name):
    with (BASE/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
t=read('summary/trajectory.csv')
s=read('supplemental/separation.csv')
def matrix(rows,key):
    return np.array([[float(r[key]) for r in rows if int(r['seed'])==seed and int(r['t'])>32] for seed in SEEDS])
a,b=plt.subplots(1,2,figsize=(12.6,5.2),gridspec_kw=dict(width_ratios=[1.23,1]))
a.subplots_adjust(left=.065,right=.97,top=.80,bottom=.235,wspace=.25)
a.patch.set_facecolor('white')
epochs=np.arange(1,31)
for ax in b:
    ax.set_xticks([1,5,10,15,20,25,30])
    ax.grid(axis='y',color='#e3eaf0')
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#A1B1C3')
    ax.tick_params(length=0,pad=6,colors='#475569')
    ax.set_xlim(1,30)
    ax.set_xlabel(txt('训练轮次','Epoch'),color='#475569')
b[0].set_title(txt('验证准确率  ·  六个初始化的平均值 (%)','Mean validation accuracy (%)'),loc='left',pad=14,fontsize=13,color='#13243a')
b[1].set_title(txt('交换优化器状态后仍保留的差距 (百分点)','Gap after state swaps (pp)'),loc='left',pad=14,fontsize=13,color='#13243a')
for k,label,c,ls in [('radam','RAdam','#047857','-'),('WWW',txt('正常预热','Warmup'),'#2563EB','-'),('spectral',txt('谱限幅','Spectral cap'),'#9060b9','--'),('PPP',txt('第 2–32 步峰值','Pulse'),'#c44d18','-'),('cold',txt('无预热','Cold'),'#666f7c','--')]:
    y=100*matrix([r for r in t if r['arm']==k],'acc').mean(0)
    b[0].plot(epochs,y,label=label,color=c,ls=ls,lw=2)
gap=matrix(s,'gap_pp')
b[1].axhline(0,color='#9c3e23',lw=1,ls='--')
b[1].plot(epochs,gap.T,color='#A7BECC',lw=1.3,alpha=.8)
b[1].plot(epochs,gap.mean(0),color='#124969',lw=2.7)
b[1].set_ylim(-.4,max(gap.flatten())+1)
b[0].legend(loc='lower center',bbox_to_anchor=(.52,-.39),ncol=3,frameon=False,fontsize=9)
a.text(.576,.065,txt('浅线为各初始化，深线为平均值。正值表示正常预热组\n的最差结果仍高于峰值组的最佳结果。','Light lines show each seed. The dark line shows the mean.\nPositive values favor W for every optimizer state.'),fontsize=10,color='#445569')
a.suptitle(txt('ViT-Tiny   /   CIFAR-10      启动阶段的影响持续到第 30 轮','ViT-Tiny   /   CIFAR-10     Startup effects at epoch 30'),x=.065,ha='left',fontsize=17,fontweight='bold',color='#13243a')
a.savefig(BASE/'curves.png',dpi=144,bbox_inches='tight',pad_inches=.18)
