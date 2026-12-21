from train import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from scipy.stats import t
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,
 'text.color':'#152F43','axes.labelcolor':'#284356','xtick.color':'#465C70','ytick.color':'#223D53'})
fig,(a,b)=plt.subplots(1,2,figsize=(13.1,6.1),dpi=155)
fig.subplots_adjust(left=.163,right=.959,top=.754,bottom=.224,wspace=.23)
fig.text(.033,.915,'同样的训练步数和相近的训练时间，结论有何不同？',fontsize=18,weight='bold')
fig.text(.034,.843,'Digits 手写数字分类    /    测试交叉熵，越低越好    /    每个点为 20 次划分的均值',fontsize=11,color='#405970')
left=[a for j in range(4)for a in load(f'final_{j}')if a['task']=='0']
right=load('budget_result')
cols=['uniform','shuffle','adam','resid','norm','one','finite','phase']
cn=['均匀有放回','随机重排','Adam','输出梯度范数','参数梯度范数','单步输出损失','16 步离散响应','选择性相位平均']
for j,(ax,vals,title) in enumerate([(a,left,'A    固定 384 步'),(b,right,'B    相近时间，约 66 至 76 毫秒')]):
    ax.set_title(title,loc='left',size=13,pad=16,weight='bold')
    ax.axhspan(-.45,1.48,color='#EAF5F2',lw=0,zorder=-3)
    ax.set_axisbelow(True)
    ax.set_xticks([.09,.11,.13,.15,.17,.19])
    ax.set_xlim(.082,.200);ax.set_ylim(-.65,7.6)
    ax.grid(axis='x',lw=.75,color='#D8E0E7')
    ax.tick_params(length=0,pad=6)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_yticks(range(7,-1,-1),labels=cn if j==0 else ['']*8)
    for k,method in enumerate(cols):
        xs=np.array([float(d['loss'])for d in vals if d['method']==method])
        assert len(xs)==20
        mu=xs.mean();err=xs.std(ddof=1)*t.ppf(.975,len(xs)-1)/np.sqrt(len(xs))
        color='#057665'if k>5 else '#476889'
        ax.hlines(7-k,mu-err,mu+err,color=color,lw=2.)
        ax.scatter(mu,7-k,c=color,edgecolors='white',lw=.65,s=60,zorder=3)
        ax.text(mu+err+.003,7-k,f'{mu:.3f}',color=color,fontsize=10,va='center')
    ax.set_xlabel('测试交叉熵',labelpad=10)
fig.text(.034,.077,'两项实验使用不同的划分。右图允许各方法在恒定与余弦学习率中选择，不能将图间差异全部归因于时间预算。',size=10,color='#456070')
fig.text(.034,.029,'横线为按划分计算的逐项 95% 区间。成对比较及多重校正另见报告。绿色标出同一物理问题下的两种 16 步抽样规则。'.replace('同一物理问题下的','本次检验的'),size=10,color='#456070')
fig.savefig(OUT/'digits.png',facecolor='white')
