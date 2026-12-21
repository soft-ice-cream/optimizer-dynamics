"""Matched test and calibration comparison, taken from the reported rows."""
from data import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
def draw():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((s for s in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if s in fonts),'DejaVu Sans')
    fg='#183346';muted='#536e7d'
    plt.rcParams.update({'font.family':font,'font.size':11,'text.color':fg,
       'xtick.color':muted,'ytick.color':fg,'axes.unicode_minus':False})
    with (OUT/'summary.csv').open(encoding='utf8') as f:
        data={(r['method'],int(r['domain']),r['stage']):r for r in csv.DictReader(f) if r['rule']=='main'}
    methods=['old','mse273','tail273','both273']
    labels=['旧 GRU','仅均方误差','加尾部惩罚','加尾部和方向惩罚']
    fig,axs=plt.subplots(2,2,figsize=(12.5,7.35))
    fig.subplots_adjust(left=.154,right=.96,top=.76,bottom=.15,hspace=.52,wspace=.46)
    fig.text(.035,.925,'固定启动时刻后，方向惩罚未带来跨工况的稳定改善',weight='bold',fontsize=18)
    fig.text(.036,.869,'每类工况 49,152 条测试轨迹    /    上排统一缩放 0.254    /    下排比较独立校准前后',fontsize=11,color=muted)
    colors=['#087a73','#b75129']
    fig.legend([Line2D([],[],marker='o',ms=8,lw=0,color=c) for c in colors],
               ['原工况','偏移工况'],loc='upper right',bbox_to_anchor=(.969,.914),frameon=False,ncol=2,handletextpad=.3)
    for ax,(key,stage,title,hi,factor) in zip(axs.flat,[
        ('floor','fixed','方向错误率（%）',4.65,100),('cvar','fixed','最差 1% 更新的平均损害',.19,1),
        ('gain_pct','fixed','固定缩放时的 MSE 降幅（%）',2.64,1),
        ('gain_pct','cal','通过风险校准后的 MSE 降幅（%）',2.64,1)]):
        ax.axhspan(-.42,.42,color='#e8f2f5')
        ax.set_title(title,loc='left',fontsize=12.5,weight='bold',pad=12,color=fg)
        ax.set_ylim(-.5,3.5);ax.set_xlim(0,hi)
        ax.set_yticks([3,2,1,0],labels)
        ax.tick_params(length=0,pad=7);ax.spines[:].set_visible(False)
        ax.get_yticklabels()[-1].set_fontweight('bold')
        ax.set_axisbelow(True);ax.grid(axis='x',lw=.7,color='#dde7eb')
        if key=='cvar':
            ax.axvline(.10,ls='--',lw=1.3,color='#87405c')
            ax.set_xticks([0,.05,.1,.15])
        for j,m in enumerate(methods):
            for i,c in enumerate(colors):
                val=factor*float(data[m,i,stage][key])
                y=3-j+.155*(1-2*i)
                ax.hlines(y,0,val,lw=2.5,alpha=.58,color=c)
                ax.scatter(val,y,s=28,color=c,zorder=3)
                ax.text(val+.025*hi,y,format(val,'.3f' if key=='cvar' else '.2f'),va='center',color=c,fontsize=9.8)
    fig.text(.038,.043,'方向错误按已启动缺口中的非正内积统计。虚线表示尾部均值上限 0.10。误差降幅相对旧历史岭回归计算，两个下图共用同一横轴范围。',color=muted,fontsize=10)
    fig.savefig(ROOT/'方向实验.png',dpi=138)
if __name__=='__main__':draw()
