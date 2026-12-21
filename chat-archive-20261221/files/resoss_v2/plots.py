"""Create the risk curves and summary using Matplotlib (no Torch needed)."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

OUT=Path(__file__).resolve().parent/'results'
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    fm.fontManager.addfont(str(font))
    plt.rcParams['font.family']=fm.FontProperties(fname=str(font)).get_name()
else:
    plt.rcParams['font.family']=['Noto Sans CJK SC','sans-serif']
plt.rcParams.update({'axes.unicode_minus':False,'text.color':'#162b40','axes.labelcolor':'#162b40',
                     'font.size':11,'xtick.color':'#466077','ytick.color':'#466077'})
colors={'fixed':'#8697A9','poly':'#A05EAA','six':'#D86916','risk':'#007775'}
names={'fixed':'固定门','poly':'二次特征门','six':'六档门','risk':'快慢相位风险门'}
styles={'fixed':'--','poly':':','six':'-','risk':'-'}
def readcsv(fname):
    with (OUT/fname).open(encoding='utf8') as file:
        return list(csv.DictReader(file))

def clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(color='#DCE5EC',linewidth=.7,zorder=0)
    ax.set_axisbelow(True)

def tradeoff(band,cost,limit,filename):
    fig,axs=plt.subplots(3,3,figsize=(12.8,9.4))
    data=readcsv('frontier.csv')
    group='独立相位' if cost=='excess_ind' else '不可见失锁'
    fig.text(.065,.938,('二倍频' if band==2 else '基频')+'遮挡预测   /   锁相收益与'+group+'代价',
             size=20,weight='bold')
    fig.text(.065,.892,'横轴越靠左、纵轴越靠上越好。每条曲线扫描门强度的 0–100%，浅色区为建议代价预算。',size=11)
    fig.legend([Line2D([0],[0],color=colors[k],lw=2.6,ls=styles[k]) for k in colors],
              list(names.values()),loc='upper left',bbox_to_anchor=(.055,.87),frameon=False,ncol=4)
    for i,(cond,n) in enumerate([('short',128),('main',512),('long',1024)]):
        for j,h in enumerate([16,64,128]):
            ax=axs[i,j]
            clean(ax)
            rows=[r for r in data if r['band']==str(band) and r['condition']==cond and int(r['h'])==h]
            xs=[100*float(r[cost]) for r in rows]
            lo,hi=min(-.7,min(xs)-.5),max(limit*1.25,max(xs)+.4)
            ax.axvspan(lo,limit,color='#EAF6F4',zorder=-2)
            ax.axvline(limit,ls='--',color='#598C8C',lw=.9)
            ax.axvline(0,color='#B1C2CE',lw=.85)
            ax.set_xlim(lo,hi)
            for method in colors:
                sel=[r for r in rows if r['method']==method]
                x=[100*float(r[cost]) for r in sel]
                y=[100*float(r['gain_lock']) for r in sel]
                ax.plot(x,y,c=colors[method],ls=styles[method],lw=2.25 if method!='poly' else 2.8)
                ax.scatter(x[-1],y[-1],s=15,c=colors[method],zorder=5)
            if not i:ax.set_title(f'遮挡 {h} 点',fontsize=13,pad=9)
            if not j:ax.set_ylabel(f'历史 {n} 点',fontsize=11)
            ax.locator_params(nbins=5)
    fig.text(.018,.467,'锁相组 MSE 降幅（%）',rotation=90,va='center',fontsize=12)
    fig.text(.52,.053,group+'组 MSE 增幅（%）',ha='center',fontsize=12)
    fig.text(.065,.012,'均相对关闭校正计算。各图坐标范围不同，曲线用于分析，测试集未参与选门。',fontsize=9,color='#587588')
    fig.subplots_adjust(left=.102,right=.967,top=.766,bottom=.118,hspace=.32,wspace=.19)
    fig.savefig(OUT/filename,dpi=150)
    plt.close(fig)

if __name__=='__main__':
    for b in [1,2]:
        tradeoff(b,'excess_ind',1.,f'band{b}_ind.png')
        tradeoff(b,'excess_break',5.,f'band{b}_break.png')
