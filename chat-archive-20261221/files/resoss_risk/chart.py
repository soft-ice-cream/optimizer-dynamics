"""Render the four comparisons from their source tables."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
root=Path(__file__).resolve().parent
def read(name):
    with (root/'results'/f'{name}.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                  'axes.unicode_minus':False,'font.size':11,'axes.labelcolor':'#4C6074','xtick.color':'#415870',
                  'ytick.color':'#415870','text.color':'#172F47','axes.titlecolor':'#172F47'})
navy,cyan,red,light='#365681','#00857D','#C76137','#DCE5ED'
fig,axs=plt.subplots(2,2,figsize=(13.6,8.8))
fig.subplots_adjust(top=.79,hspace=.65,wspace=.30,bottom=.112,left=.10,right=.96)
fig.text(.038,.935,'辅助测点什么时候值得用？',fontsize=22,weight='bold')
fig.text(.04,.891,'模拟中，改用历史辨识的开环作为参照后，逐步限额降低了 12.46% 的误差。收益集中在对目标敏感的测点。',fontsize=12,color='#425E73')
def prep(ax,title,subtitle,axis='y'):
    ax.text(0,1.19,title,transform=ax.transAxes,fontsize=14,weight='bold')
    ax.text(0,1.056,subtitle,transform=ax.transAxes,fontsize=10,color='#536D81')
    ax.spines[:].set_visible(False)
    ax.grid(axis=axis,color=light,lw=.8)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
a=read('anchor')
x=axs[0,0]
prep(x,'A   估计目标响应的误差降幅','独立测试 6,000 条  ·  相对多模型历史开环，越高越好','x')
rows={i['method']:i for i in a if i['group']=='all'}
ys=np.arange(5)
values=[float(rows[n]['gain_history']) for n in ['point_history','mid_history','point_fixed','point_enhanced_history','point_gru_history']]
x.barh(ys,values,color=[cyan,navy,navy,navy,navy],height=.6)
x.set_yticks(ys,['逐步投影','区间中点','旧参照投影','增强 GRU 投影','原始 GRU 投影'])
x.set_xlim(0,15.5)
x.set_xticks([0,5,10,15],['0','5%','10%','15%'])
x.invert_yaxis()
for j,v in enumerate(values):x.text(v+.2,j,f'{v:.2f}%',va='center',fontsize=10)
x=axs[0,1]
prep(x,'B   收益随测点位置变化','同一批轨迹  ·  横轴为目标分量在辅助测量中的系数 λ')
sub=[i for i in a if i['method']=='point_history' and i['group'] not in ('all','same','mirror')]
v=[float(i['gain_history']) for i in sub]
t=np.arange(6)
x.bar(t,v,color=[navy]*4+[cyan]*2,width=.59)
x.set_xticks(t,['0','0.03','0.10','0.25','0.50','1.00'])
x.set_yticks([0,15,30,45],['0','15%','30%','45%'])
x.set_ylim(0,59)
for i,u in enumerate(v):x.text(i,u+1.3,f'{u:.2f}%',ha='center',fontsize=10)
x=axs[1,0]
prep(x,'C   重复校准后，方法排名会改变','早期实验  ·  相对标称开环降幅，每条线连接同一校准集')
s=read('stability')
def get(n):return np.array([float(i['gain']) for i in s if i['method']==n and i['policy']=='both'])
p,l=get('point288'),get('ledger288')
for u,v in zip(p,l):
    col=cyan if u>v else red
    x.plot([0,1],[u,v],color=col,alpha=.39,lw=1.2,marker='o',ms=3.5)
for j,z in enumerate([p,l]):
    x.scatter(j,z.mean(),s=55,color=navy,zorder=5)
    x.text(j+(-.055 if not j else .055),z.mean(),f'均值 {z.mean():.2f}%',ha='right' if not j else 'left',va='center',fontsize=10)
x.set_xticks([0,1],['逐步限额','累积限额'])
x.set_xlim(-.45,1.45);x.set_ylim(3.8,16)
x.set_yticks([5,10,15],['5%','10%','15%'])
x.text(.01,.06,f'逐步限额在 {sum(p>l)} / {len(p)} 次校准中领先',transform=x.transAxes,color=cyan)
x=axs[1,1]
prep(x,'D   真实结构的短历史校准存在风险','6 个试次等权  ·  59 个新缺口，能量归一化误差越低越好')
m=json.loads((root/'real'/'metrics.json').read_text(encoding='utf8'))
for j,(k,c,n) in enumerate([('fir',navy,'局部 FIR'),('blend',red,'留段混合'),('protected',cyan,'分块保护')]):
    x.bar(np.arange(3)+(j-1)*.235,[m[h]['all_trials'][k] for h in ['256','1024','4096']],width=.21,color=c,label=n)
x.set_ylim(0,.099);x.set_yticks([0,.02,.04,.06,.08])
x.set_xticks(np.arange(3),['0.512 秒','2.048 秒','8.192 秒'])
x.legend(frameon=False,loc='upper right',ncol=3,fontsize=9,handlelength=1.1,columnspacing=1.1)
fig.text(.042,.027,'A、B 使用历史开环作性能参照。C 另用 30 份校准集与共同的 6,000 条测试轨迹。D 仅验证局部线性校正，遮挡由人工生成。',color='#506780',fontsize=10)
fig.savefig(root/'对照结果.png',dpi=150,facecolor='white')
