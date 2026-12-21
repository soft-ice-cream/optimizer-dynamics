from data import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
def chart():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((s for s in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if s in fonts),'DejaVu Sans')
    mpl.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':10.5,
                         'text.color':'#18364b','axes.labelcolor':'#18364b','xtick.color':'#526976'})
    C=['#067d75','#bc562e']
    fig,axs=plt.subplots(2,2,figsize=(12.5,7.3))
    fig.subplots_adjust(top=.77,bottom=.144,left=.131,right=.973,hspace=.49,wspace=.36)
    fig.text(.037,.928,'双约束训练扩大了有效更新范围，偏移工况的错误率接近上限',fontsize=18,weight='bold')
    fig.text(.038,.868,'第二轮独立测试   /   每类工况 18,000 条轨迹   /   各方法按冻结规则运行',fontsize=11.3,color='#526976')
    fig.legend([Line2D([],[],marker='o',color=c,lw=0,ms=8) for c in C],['原工况','偏移工况'],
               frameon=False,loc='upper right',bbox_to_anchor=(.964,.916),ncol=2,handletextpad=.25)
    names=['legacy','tuned','vfreq273','v273']
    labels=['旧模型','重调固定规则','仅约束错误率','双约束网络']
    def rows(f):return list(csv.DictReader((OUT/f).open(encoding='utf8')))
    d={(r['name'],int(r['domain'])):r for r in rows('vdiagnosis.csv') if r['scenario']=='calibrated'}
    exact={(r['name'],int(r['domain'])):r for r in rows('vsummary.csv') if r['stage']=='cal'}
    specs=[('effective_pct','有效覆盖率（%）',8,16.5,None),('gain_pct','总体 MSE 降幅（%）',.7,1.8,None),
           ('wrong_pct','更新后整段误差增大的比例（%）',0,6.2,5.),('cvar','最差 1% 已更新缺口的平均损害',0,.111,.10)]
    for ax,(key,title,lo,hi,limit) in zip(axs.flat,specs):
        ax.axhspan(-.39,.39,color='#edf5f8')
        ax.set_title(title,loc='left',fontweight='bold',fontsize=12.2,pad=10)
        ax.spines[:].set_visible(False)
        ax.set_yticks([3,2,1,0],labels)
        ax.set_ylim(-.5,3.5);ax.set_xlim(lo,hi)
        ax.tick_params(length=0,pad=7)
        ax.tick_params(axis='y',colors='#18364b')
        ax.get_yticklabels()[-1].set_fontweight('bold')
        ax.grid(axis='x',lw=.65,c='#dce5e9')
        ax.set_axisbelow(True)
        if limit is not None:ax.axvline(limit,color='#96516d',ls='--',lw=1.4)
        for j,m in enumerate(names):
            for i,c in enumerate(C):
                r=d[m,i]
                x,l,h=(float(r[key+s]) for s in ('','_lo','_hi'))
                if key=='wrong_pct':l,h=[100*float(exact[m,i]['wrong_'+s]) for s in ('lo','hi')]
                y=3-j+(.14 if i==0 else -.14)
                ax.plot([l,h],[y,y],color=c,lw=1.6)
                ax.scatter([x],[y],s=32,color=c,zorder=5)
    fig.text(.04,.045,'横线为逐项 95% 区间，虚线为风险上限。误差降幅以历史岭回归为参照。仅约束错误率的模型在部署前也接受两项风险校准。',fontsize=10,color='#435f71')
    fig.savefig(ROOT/'独立测试.png',dpi=160)
if __name__=='__main__':chart()
