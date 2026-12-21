"""Independent domains. Each pair in this figure has the same reference, records and budget."""
from data import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
def draw():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((k for k in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if k in fonts),'DejaVu Sans')
    ink='#153347';muted='#486177'
    matplotlib.rcParams.update({'font.family':font,'font.size':10.8,'text.color':ink,'ytick.color':ink,'xtick.color':muted,'axes.unicode_minus':False})
    with (OUT/'summary.csv').open(encoding='utf8') as f:d={(r['name'],int(r['domain'])):r for r in csv.DictReader(f)}
    methods=['one273','repeat273','second273','difference','two273']
    names=['原测点 GRU','原位重复测量 GRU','仅新测点 GRU','双测点几何差分','双测点 GRU']
    cols=['#00796d','#bc5424']
    fig,ax=plt.subplots(2,2,figsize=(13.2,8.5))
    fig.subplots_adjust(left=.15,right=.963,top=.78,bottom=.14,wspace=.44,hspace=.42)
    fig.text(.033,.925,'增加不同位置的观测，能否在同样的风险约束下改善重建？',fontsize=18,weight='bold')
    fig.text(.034,.866,'同一历史岭回归参照    /    每组 49,152 条独立测试轨迹    /    各方法独立校准',fontsize=11,color=muted)
    fig.legend([Line2D([],[],color=c,marker='o',ms=8,lw=0) for c in cols],['原工况','偏移工况'],
           loc='upper right',bbox_to_anchor=(.973,.907),frameon=False,ncol=2,handletextpad=.2)
    spec=[('effective','有效更新覆盖率（%）',100.,None),('gain_pct','整体 MSE 降幅（%）',1.,None),
          ('wrong','实际更新中的错误率（%）',100.,5.),('cvar','最差 1% 更新的平均损失增量',1.,.1)]
    for a,(k,title,factor,limit) in zip(ax.flat,spec):
        values=np.array([[float(d[m,i][k])*factor for i in (0,1)] for m in methods])
        left=min(0.,np.nanmin(values)*1.07)
        right=max(limit or 0.,np.nanmax(values))
        span=right-left
        a.set_xlim(left,right+.20*span)
        if k=='effective':a.set_xticks([0,20,40,60,80,100])
        a.set_ylim(-.5,4.5)
        a.axhspan(-.43,.43,color='#e7f2f5')
        a.spines[:].set_visible(False);a.set_axisbelow(True)
        a.grid(axis='x',lw=.8,color='#dce6ec');a.tick_params(length=0,pad=7)
        a.set_yticks([4,3,2,1,0],names)
        a.get_yticklabels()[-1].set_fontweight('bold')
        a.set_title(title,fontsize=12.5,loc='left',weight='bold',pad=11,color=ink)
        if limit:a.axvline(limit,lw=1.3,ls='--',c='#a44255')
        if left<0:a.axvline(0,lw=.9,c=muted)
        for j,m in enumerate(methods):
            for i,c in enumerate(cols):
                v=values[j,i];y=4-j+.164*(1-2*i)
                if np.isnan(v):
                    a.text(.02*span,y,'无更新',c=c,va='center',size=9)
                    continue
                a.hlines(y,min(0,v),max(0,v),lw=2.6,colors=c,alpha=.58)
                a.scatter([v],[y],s=27,color=c,zorder=6,clip_on=False)
                label=format(v,'.4f' if k=='cvar' else ('.3f' if k in ('wrong','effective') else '.2f'))
                text_x=.008 if k=='cvar' and -.04<v<0 else v+.018*span
                a.text(text_x,y,label,color=c,va='center',fontsize=9.5,
                       bbox=dict(facecolor='#e7f2f5' if j==4 else 'white',edgecolor='none',pad=.2,alpha=.92))
    fig.text(.035,.051,'虚线为风险上限。尾部统计保留损失增量的符号，负值表示最差 1% 的平均误差仍下降。图中不含未见的传感器反相测试。',fontsize=10,color=muted)
    fig.savefig(ROOT/'双测点对照.png',dpi=136)
if __name__=='__main__':draw()
