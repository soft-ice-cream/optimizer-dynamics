"""Render the summary chart from CSV and JSON without retraining."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from data import ROOT,OUT,REGIMES
import csv,json
from pathlib import Path

font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
else: plt.rcParams['font.family']=['Noto Sans CJK SC','sans-serif']
plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':'#182f44',
                     'axes.labelcolor':'#30516a','xtick.color':'#486173','ytick.color':'#29465a'})
teal='#067f76'
blue='#356ab5'
red='#be582e'
ink='#182f44'
with (OUT/'metrics.csv').open() as f:
    R={(r['split'],r['condition'],r['method']):float(r['mse']) for r in csv.DictReader(f) if r['band']=='2'}
with (OUT/'paired.csv').open() as f:
    P={(r['split'],r['method'],r['reference']):[float(r[k]) for k in ('gain_pct','low_pct','high_pct')]
       for r in csv.DictReader(f) if r['band']=='2' and r['condition']=='all' and r['group']=='balanced'}
real=json.loads((ROOT/'real'/'screen.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(14,9.8))
fig.subplots_adjust(left=.111,bottom=.12,right=.949,top=.795,hspace=.59,wspace=.40)
fig.text(.046,.937,'ResOSS  3.0     /     二倍频相量预测',fontsize=12,color=teal,weight='bold')
fig.text(.045,.884,'哪些信息有助于预测缺失的二倍频？',fontsize=23,weight='bold')
fig.text(.046,.845,'合成数据检验频率跟踪与神经网络加权。NSynth 录音单独检验可见基频的贡献。',fontsize=12,color='#486173')
def setup(ax,title):
    ax.set_title(title,fontsize=13.8,weight='bold',loc='left',pad=15)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dfebee',lw=1)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0,pad=6)
a=axes[0,0]
setup(a,'A   跟踪方法的误差随场景变化')
y=np.arange(7)
for method,label,c,marker in [('chirp_six','线性调频搜索','#879ba9','o'),('UKF','单个 UKF',blue,'s'),('EKF_bank','EKF 组',teal,'D')]:
    x=[R['test',r,method] for r in REGIMES]
    a.scatter(x,y+{'o':-.18,'s':0,'D':.18}[marker],s=42,marker=marker,color=c,label=label,edgecolor='white',lw=.7,zorder=3)
a.set_yticks(y,['稳频','线性调频','正弦调频','频率扩散','频率跳变','交叉干扰','锁相切换'])
a.set_ylim(6.6,-.75)
a.set_xlim(.25,1.55)
a.legend(frameon=False,fontsize=9.5,ncols=3,loc='upper center',columnspacing=1,handletextpad=.25,bbox_to_anchor=(.46,-.19))
a.set_xlabel('末端复相量 MSE，越小越好')
a=axes[0,1]
setup(a,'B   独立复核中哪些输入有用')
keys=['safe_likelihood','safe_variance','safe_wide','safe_global','safe_augmented','safe_evidence']
x=np.array([R['fresh','all',k] for k in keys])
y=np.arange(len(x))
a.hlines(y,.49,x,color='#d6e7ea',lw=3)
a.scatter(x,y,color=['#879ba9',blue,blue,blue,teal,teal],s=80,zorder=3)
for xx,yy in zip(x,y): a.text(xx+.002,yy,f'{xx:.4f}',va='center',fontsize=10)
a.set_yticks(y,['似然加权','候选＋方差','仅候选加宽','候选＋全程证据','全部特征','去掉显式方差'])
a.set_ylim(5.6,-.75)
a.set_xlim(.49,.557)
a.set_xlabel('风险校准后的 MSE，越小越好')
def intervals(ax,rows,labels,lim):
    yy=np.arange(len(rows))
    ax.axvline(0,color='#7b98a6',lw=1.1)
    for j,(x,l,h) in enumerate(rows):
        c=teal if l>0 else red
        ax.hlines(j,l,h,color=c,lw=2)
        ax.scatter([x],[j],s=65,color=c,zorder=3)
        ax.text(h+(lim[1]-lim[0])*.02,j,f'{x:+.1f}%',color=c,va='center',fontsize=10)
    ax.set_yticks(yy,labels)
    ax.set_xlim(*lim)
    ax.set_ylim(len(rows)-.45,-.7)
    ax.set_xlabel('相对误差降幅（%），正值表示改善')
a=axes[1,0]
setup(a,'C   神经加权相对各对照的降幅')
intervals(a,[P[s,'safe_augmented',k] for s,k in [('fresh','safe_likelihood'),('fresh','safe_wide'),('fresh','likelihood'),
    ('fresh','safe_evidence'),('stress','safe_likelihood')]],['校准似然组','等规模网络','原始似然组','去方差网络','校准组 / 强噪声'],(-1,10))
a=axes[1,1]
setup(a,'D   真实录音中加入可见基频的收益')
rows=[]
for z in [real['pooled'],*(real['ms'].values()),real['coherence']['high'],real['coherence']['low']]:
    v=z['comparisons']['paired_over_own']
    rows.append((v['reduction_pct'],*v['ci95_pct']))
intervals(a,rows,['总体','64 ms','128 ms','256 ms','512 ms','高相干','低相干'],(-15,61))
fig.text(.046,.027,'A、B、C 为不同对照下的合成结果。C 为配对 95% 区间。D 为独立岭回归试验，按 25 个乐器重采样，受已知音高与单频点遮挡限制。',fontsize=10,color='#476474')
fig.savefig(ROOT/'对照结果.png',dpi=155,facecolor='white')
