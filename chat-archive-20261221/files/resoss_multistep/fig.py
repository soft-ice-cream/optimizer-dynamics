from pathlib import Path
import numpy as np
import csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import LogLocator
out=Path(__file__).resolve().parent/'out'
with (out/'local_checks.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,
                     'text.color':'#172E41','axes.labelcolor':'#172E41','xtick.color':'#445B67','ytick.color':'#445B67'})
fig,(ax,bx)=plt.subplots(1,2,figsize=(12.5,5.55),dpi=150)
fig.subplots_adjust(left=.082,bottom=.25,right=.966,top=.72,wspace=.32)
fig.text(.026,.904,'什么时候可以平均掉振荡相位？',size=19,weight='bold')
fig.text(.028,.829,'左图是严格可解的一个模态，右图是 Digits 分类网络的 180 个训练检查点。',size=11,color='#465E71')
blue='#305F9C';teal='#02776D';orange='#B74F16'
for q in (ax,bx):
    q.set_axisbelow(True);q.tick_params(length=0,pad=5)
    q.grid(axis='y',color='#E0E8ED',lw=.8)
    for s in q.spines.values():s.set_visible(False)
b=.9; a=1+b-.5
n=np.arange(1,17)
x=np.ones(2);y=np.array([.5,1.])
diff=[]
for t in n:
    x,y=a*x-b*y,x
    diff.append(.5*(x[0]**2-x[1]**2))
diff=np.array(diff)
z=.5*b/(2*(b-a*a/4))*.025*b**n
ax.plot(n,diff,'o-',color=blue,lw=1.8,ms=5,label='保留相位')
ax.plot(n,z,'--',color=orange,lw=2,label='相位平均')
ax.axhline(0,color='#94A4B2',lw=1,zorder=0)
ax.set_title('A    同一初态，最优动作会随评价时刻改变',loc='left',pad=19,size=12.5,weight='bold')
ax.set(ylim=(-.31,.405),xlim=(.3,16.55),xlabel='从干预时刻起的训练步数',ylabel='损失差（保留动量 − 消去动量）',xticks=[1,3,5,7,9,11,13,15])
ax.legend(frameon=False,ncols=2,loc='upper right',fontsize=10)
ax.annotate('消去更好',(1,.32625),(2.0,.335),color=blue,va='center')
ax.annotate('保留更好',(3,diff[2]),(4.,-.252),color=blue,va='center')
bx.set_title('B    局部模型失稳时，损失差的估计误差更大',loc='left',pad=19,size=12.5,weight='bold')
for stable,c,lab in [(1,teal,'稳定（143）'),(0,orange,'失稳（37）')]:
    q=[r for r in rows if int(r['stable'])==stable]
    bx.scatter([float(r['rho'])for r in q],[float(r['single_error'])for r in q],color=c,alpha=.78,edgecolors='white',lw=.42,s=25,label=lab)
bx.axvline(1,color='#485B66',lw=1,ls='--')
bx.set(yscale='log',xlabel='冻结单模态二阶矩的谱半径',ylabel='第 32 步训练损失差的绝对误差',xlim=(.875,1.38),xticks=[.9,1,1.1,1.2,1.3])
bx.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
bx.minorticks_off()
bx.legend(frameon=False,loc='lower right',fontsize=10)
fig.text(.03,.084,'图 A 取动量系数 0.9、曲率 1、学习率 0.5。橙色虚线在整个窗口内均偏向消去动量。',size=10,color='#435C70')
fig.text(.03,.037,'图 B 以 128 对续训的平均差为参照。稳定性仅指冻结的单模态模型，37 个失稳点全部来自同一组超参数。',size=10,color='#435C70')
fig.savefig(out/'phase.png',facecolor='white')
