"""Generate the two report figures entirely from archived CSV tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import ScalarFormatter,FuncFormatter
here=Path(__file__).resolve().parent
out=here/'figures'
out.mkdir(exist_ok=True)
def table(name):
    with (here/'results'/(name+'.csv')).open(encoding='utf8')as f:return list(csv.DictReader(f))
col={'ink':'#182944','mid':'#426084','gray':'#748397','light':'#D8E2EB','sea':'#007C75',
     'red':'#BD4C34','gold':'#A26115','navy':'#294F7A'}
for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei'):
    if any(t.name==f for t in font_manager.fontManager.ttflist):break
else:raise RuntimeError('A Chinese font is needed to redraw the figures.')
mpl.rcParams.update({'font.family':f,'font.size':12,'axes.unicode_minus':False,'text.color':col['ink'],
    'axes.labelcolor':col['ink'],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':col['light'],'xtick.color':col['mid'],'ytick.color':col['mid'],'figure.facecolor':'white',
    'savefig.facecolor':'white','xtick.major.size':0,'ytick.major.size':0,'mathtext.fontset':'dejavusans'})
def header(fig,title,sub):
    fig.text(.055,.92,title,fontsize=22,fontweight='bold',va='center')
    fig.text(.055,.845,sub,fontsize=12,color=col['mid'],va='center')
def foot(fig,x):
    fig.text(.055,.058,x,fontsize=10,color=col['mid'],va='center')
def save(fig,name):
    fig.savefig(out/(name+'.png'),dpi=148)
    plt.close(fig)
def performance():
    a={(v['group'],v['name']):v for v in table('mixed_means')}
    f=plt.figure(figsize=(13.3,6.8))
    header(f,'只更换神经网络的训练标签，数值误差能减少多少？',
         'C 组独立确认    /    相同慢流特征与网络    /    每个候选平均 21 个角度求解    /    两项指标均为越低越好')
    tags=['C1','C2','C3','C4','main','drop_C2']
    names=['C1    短时，强钟','C2    长时，强钟','C3    1∶2，强钟','C4    长时，弱钟','四组等权','剔除 C2']
    levels=np.arange(len(tags))[::-1]
    for idx,(metric,lab)in enumerate([('density','对数密度绝对差  × 1000  nat'),('posterior','后验概率绝对差  × 1000')]):
        ax=f.add_axes([.193+.411*idx,.235,.335,.475])
        ax.set_title(lab,loc='left',fontsize=13,fontweight='bold',pad=12)
        ax.axhspan(.6,1.4,color='#ECF7F4')
        ax.set_axisbelow(True)
        ax.set_xscale('log')
        for k,c,m,h in [('real_hybrid','red','s','随机终点误差监督'),('field_hybrid','sea','o','确定性场差监督')]:
            w=np.array([float(a[g,k][metric])*1000 for g in tags])
            if k=='real_hybrid':old=w
            else:ax.hlines(levels,w,old,color='#B6CAD4',linewidth=2.5)
            ax.scatter(w,levels,s=81,c=col[c],marker=m,edgecolors='white',linewidths=.9,label=h,zorder=5)
            for j in [1,4,5]:
                ax.annotate(format(w[j],'.3g'),(w[j],levels[j]),textcoords='offset points',
                    xytext=(-8 if k=='field_hybrid'else 8,0),va='center',ha='right'if k=='field_hybrid'else'left',
                    color=col[c],fontsize=10,fontweight='bold')
        ax.set_xlim((.0029,7.)if idx==0 else (.00045,1.1))
        ax.set_xticks([.005,.02,.1,.5,2]if idx==0 else [.001,.005,.02,.1,.5])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,i:f'{x:g}'))
        ax.set_yticks(levels,names if idx==0 else ['']*len(tags))
        ax.set_ylim(-.5,5.55)
        ax.grid(axis='x',linewidth=.8,color=col['light'])
        ax.tick_params(axis='both',pad=8,labelsize=11)
        if idx==0:
            f.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.53,.125),ncol=2,frameon=False)
    foot(f,'参照为同一 321 角有限预测器。横轴为对数刻度。四组共 40960 次判断，20 轮独立设计，五个初值先评分后平均。')
    save(f,'continuous')
def mechanism():
    f=plt.figure(figsize=(13.3,6.8))
    header(f,'内共振谐波解释了加速，也预言了混叠',
         '左图检验内区误差随快周期数的变化。右图展示同样 11 个角度位置，怎样丢失或恢复最高次正弦分量。')
    ax=f.add_axes([.09,.235,.365,.49])
    a=table('curve_fourier_limit')
    for mode,c,l,m in [('plain','red','局部插值','o'),('foreign','gray','错阶去趋势','x'),('harmonic','sea','正确谐波去趋势','o')]:
        b=[v for v in a if v['m']=='3'and v['n']=='11'and v['name']==mode]
        t=np.array([int(v['K'])for v in b]);q=np.array([float(v['core'])for v in b])
        ax.loglog(t,q,marker=m,color=col[c],lw=2.1,ls='--' if m=='x'else '-',markersize=5,label=l)
    ax.set_title('中央 161 个角的最大参数误差',loc='left',fontsize=13,fontweight='bold',pad=11)
    ax.set_xticks([4,8,16,32,64,128,256,512],['4','8','16','32','64','128','256','512'])
    ax.set_ylim(2.e-7,.13)
    ax.tick_params(labelsize=10,pad=6)
    ax.grid(color=col['light'],lw=.7)
    ax.legend(loc='lower left',frameon=False,fontsize=10)
    ax.set_xlabel('快周期数 K',labelpad=8)
    a=table('knots_design_b')
    ax=f.add_axes([.55,.235,.385,.49])
    ax.set_title('B5 工况的最高次谐波  sin(6ℓ)',loc='left',fontsize=13,fontweight='bold',pad=11)
    grid=np.linspace(-9,9,321)*np.pi/5.4
    x=np.linspace(grid[80],grid[240],1000)
    ax.plot(x,np.sin(6*x),lw=2,color='#91A8BD')
    ax.axhline(0,color=col['light'],linewidth=1)
    for k,c,l,m in [('uniform','red','等距位置，秩为 6','s'),('risk','sea','方差选点，秩为 7','o')]:
        z=next(v for v in a if v['group']=='B5'and v['n']=='11'and v['kind']==k)
        x=grid[np.array(z['nodes'].split(),int)]
        ax.scatter(x,np.sin(6*x),color='white'if k=='risk'else col[c],edgecolors=col[c],
                   s=77 if k=='risk'else 41,linewidths=2,label=l,zorder=3)
    ax.set_xlim(-2.8,2.8);ax.set_ylim(-1.75,1.19)
    ax.set_yticks([-1,0,1]);ax.tick_params(pad=6,labelsize=10)
    ax.set_xlabel('终端共钟角 ℓ（弧度）',labelpad=8)
    ax.legend(loc='lower center',ncol=2,frameon=False,fontsize=9)
    foot(f,'左图使用固定慢时长和 1∶3 内共振的内区例子。右图的满秩只排除这一种混叠，不能保证全部工况的预测误差更低。')
    save(f,'mechanism')
if __name__=='__main__':
    performance();mechanism()
    print('figures ready')
