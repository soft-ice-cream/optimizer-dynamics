"""Four comparisons using the frozen results."""
from data import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
if Path('C:/Windows/Fonts/msyh.ttc').exists():font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
ink='#162F48';blue='#44648A';green='#008273';orange='#C45F32';soft='#586F86'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
 'axes.unicode_minus':False,'font.size':10,'axes.labelcolor':soft,'xtick.color':soft,'ytick.color':soft,'text.color':ink})
def readrows(k):
    with (ROOT/k).open(encoding='utf8') as f:return list(csv.DictReader(f))
res=readrows('results/summary.csv')
extra=readrows('results/severity.csv')
sub=readrows('results/subgroups.csv')
real=readrows('real/summary.csv')
fig,axes=plt.subplots(2,2,figsize=(13.1,8.3))
fig.subplots_adjust(top=.79,left=.10,right=.965,bottom=.12,hspace=.69,wspace=.30)
fig.text(.042,.93,'控制辅助测点更新的风险',fontsize=22,weight='bold')
fig.text(.043,.884,'同样的 GRU 和校准方法下，惩罚整段损失超限可以保留更多重建收益，但严重失误仍需单独处理。',fontsize=12,color=soft)
def setup(a,title,desc,axis='y'):
    a.text(0,1.19,title,transform=a.transAxes,fontsize=13,weight='bold')
    a.text(0,1.055,desc,transform=a.transAxes,color=soft,fontsize=10)
    a.spines[:].set_visible(False)
    a.tick_params(length=0,pad=6)
    a.set_axisbelow(True);a.grid(axis=axis,color='#DFE7EF')
def record(m,p,split='test'):
    return next(r for r in res if r['method']==m and r['target']=='record' and r['split']==split and r['policy']==p)
a=axes[0,0]
setup(a,'A   同一校准规则下的误差改善','相对学习的历史开环，6,000 条轨迹，降幅越大越好','x')
for j,(m,p) in enumerate([('mse273','full'),('tail273','full'),('mse273','global'),('tail273','global')]):
    r=record(m,p)
    y=[0,1,2.6,3.6][j]
    val=float(r['gain'])
    a.barh(y,val,color=blue if j%2==0 else green,height=.64)
    a.text(val+.35,y,f'{val:.2f}%',va='center')
a.set_yticks([0,1,2.6,3.6],['普通训练','惩罚超限','普通 + 校准','惩罚 + 校准'])
a.set_xlim(0,22.8);a.invert_yaxis();a.set_xticks([0,5,10,15,20],['0','5%','10%','15%','20%'])
a=axes[0,1]
setup(a,'B   换到未见工况，原保证会失效','惩罚超限的 GRU，超限率越低越好')
for j,split in enumerate(['test','shift']):
    v=[100*float(record('tail273',p,split)['violation']) for p in ['global','group','noise_global']]
    x=np.arange(3)+.17*(2*j-1)
    a.bar(x,v,width=.32,color=[green,orange][j],label=['同分布','分布改变'][j])
    for s,u in zip(x,v):a.text(s,u+.25,f'{u:.2f}%',ha='center',fontsize=9)
a.set_xticks(range(3),['总体校准','按位置校准','更严格的总体校准'])
a.axhline(5,color=blue,linestyle='--',lw=1)
a.set_ylim(0,11.8);a.set_yticks([0,2.5,5,7.5,10],['0','2.5%','5%','7.5%','10%'])
a.legend(frameon=False,loc='upper right',ncol=2,fontsize=9)
a=axes[1,0]
setup(a,'C   最差 1% 轨迹上的平均额外损失','独立复核的另 6,000 条轨迹，相对同一历史开环，越低越好')
for j,m in enumerate(['mse273','tail273','square273']):
    r=next(x for x in extra if x['split']=='test' and x['method']==m and x['policy']=='original')
    v=float(r['worst1'])
    a.bar(j,v,width=.59,color=[blue,orange,green][j])
    a.text(j,v+.01,f'{v:.3f}',ha='center')
a.set_ylim(0,.36);a.set_xticks(range(3),['普通训练','惩罚超限','再加平方惩罚'])
a=axes[1,1]
setup(a,'D   实测中，长滤波器解释了大部分改善','7 个留出试次，126 个缺口，历史能量归一化误差越低越好')
def get(n):return next(x for x in real if x['method']==n and x['policy']=='full' and x['group']=='all')
r=get('mixture')
values=[float(r['base']),float(get('fir512')['loss']),float(r['loss'])]
for j,v in enumerate(values):
    a.bar(j,v,width=.59,color=[blue,blue,green][j])
    a.text(j,v+.012,f'{v:.5f}',ha='center')
a.set_xticks(range(3),['64 抽头 FIR','512 抽头 FIR','学习混合'])
a.set_ylim(0,.4)
fig.text(.04,.029,'A 至 C 为仿真，使用带噪记录评分。B 虚线为 5% 参考值。D 使用实测加速度及人工遮挡，检验局部线性滤波组合，未在现场部署 GRU。',color=soft,fontsize=10)
fig.savefig(ROOT/'实验对照.png',dpi=130,facecolor='white')
