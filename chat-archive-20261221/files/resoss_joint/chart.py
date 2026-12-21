"""One independent test comparison with the correct denominator throughout."""
from data import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
path=Path('C:/Windows/Fonts/msyh.ttc')
if path.exists():font_manager.fontManager.addfont(str(path))
ink='#142C43';blue='#436694';teal='#008576';orange='#B5562C';soft='#4B647C'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                      'font.size':10,'axes.unicode_minus':False,'text.color':ink,
                      'xtick.color':soft,'ytick.color':soft})
with (OUT/'wide_summary.csv').open(encoding='utf8') as f:tab=list(csv.DictReader(f))
fig,axes=plt.subplots(2,2,figsize=(13,8.3))
fig.subplots_adjust(top=.736,bottom=.145,left=.09,right=.965,hspace=.77,wspace=.24)
fig.text(.045,.927,'错误更新的频率和损害能否一起降低？',fontsize=21,weight='bold')
fig.text(.047,.874,'两类工况各 12,000 条新仿真轨迹，使用同一冻结策略。上排仅统计已更新缺口，下排统计全部缺口。',fontsize=12,color=soft)
def series(m,k):
    r=[d for d in tab if d['method']==m]
    return np.array([float(z[k]) for z in r])
x=np.arange(2)
def panel(ax,title,desc,key,ylim,unit,cut=None):
    ax.text(0,1.22,title,transform=ax.transAxes,fontsize=13,weight='bold')
    ax.text(0,1.08,desc,transform=ax.transAxes,fontsize=10,color=soft)
    ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',color='#DDE5ED')
    ax.tick_params(length=0,pad=5)
    ax.set_xticks(x,['原工况','偏移工况'])
    ax.set_ylim(0,ylim)
    ax.set_xlim(-.54,1.54)
    if cut:ax.axhline(cut,color=orange,linestyle=(0,(4,3)),lw=1.4)
    for j,(m,c,label) in enumerate([('earlier',blue,'只训练原工况'),('unscaled','#A2B6CE','两工况训练，未缩放'),('wide',teal,'两工况训练，联合校准')]):
        if key=='coverage' and m=='unscaled':continue
        xx=x+.245*(j-1) if key!='coverage' else x+.15*(j-1)
        val=series(m,key)*(100 if unit and key!='gain' else 1)
        assert val.max()<.93*ylim
        ax.bar(xx,val,width=.215 if key!='coverage' else .26,color=c,label=label)
        for a,b in zip(xx,val):
            text=f'{b:.2f}%' if unit else f'{b:.4f}'
            ax.text(a,b+.03*ylim,text,fontsize=9.7,ha='center',weight='bold' if j==2 else 'normal')
    if unit:ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=100,decimals=0))
panel(axes[0,0],'A   更新后变差的比例','任意正的额外损失都计为错误，虚线为 5% 目标','wrong_active',10.5,True,5.)
panel(axes[0,1],'B   最差 1% 的平均额外损失','按实际更新的缺口排序，虚线为 0.10 目标','cvar_active',.21,False,.1)
panel(axes[1,0],'C   有多少缺口得到更新','至少一次非零校正计为更新。缩放前后覆盖率相同。','coverage',22,True)
panel(axes[1,1],'D   整体均方误差降幅','相对仅使用双通道历史的岭回归，越大越好','gain',4,True)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.043,.866),ncol=3,frameon=False,fontsize=10)
fig.text(.046,.056,'两工况方案使用两类完整记录训练和校准。偏移工况仅对旧策略是未见条件。网络、触发阈值与校准尺度均在新测试前冻结。',fontsize=10,color=soft)
fig.savefig(ROOT/'联合风险对照.png',dpi=128,facecolor='white')
