from results import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'font.size':10,'axes.unicode_minus':False,
     'text.color':'#163047','axes.labelcolor':'#163047','xtick.color':'#3d5366','ytick.color':'#3d5366'})
a=pd.read_csv(OUT/'all_changes.csv')
t=pd.read_csv(OUT/'noise_tests.csv')
fig,(ax,bx)=plt.subplots(1,2,figsize=(12.2,4.7),gridspec_kw={'width_ratios':[1,1.09],'wspace':.45})
fig.subplots_adjust(left=.142,right=.975,top=.77,bottom=.205)
ax.set_title('1    加入一项信息，会改变几次步长选择？',loc='left',pad=38,weight='bold',fontsize=12)
ax.text(0,1.082,'与完整预测相比，96 个训练状态中的分歧次数',transform=ax.transAxes,color='#496176',fontsize=9.5)
labels=['所有随机项都省去','梯度与曲率视为独立','固定起点噪声','只保留均值路径激励','只保留模态能量反馈']
order=['det','indep','add','drive','energy']
y=np.arange(len(order))
for h,tag,col in [(0,'固定投影外步长','#146779'),(1,'匹配首步梯度更新均方长度','#a8c9d9')]:
    v=a[a.arm==h].set_index('other').loc[order,'changes'].to_numpy()
    pos=y+.17*(2*h-1)
    ax.barh(pos,v,.29,color=col,label=tag)
    for i,z in enumerate(v):
        ax.text(z+1.5,pos[i],str(z),ha='left',va='center',color='#204960',fontsize=10)
ax.set_yticks(y,labels)
ax.invert_yaxis()
ax.set_xlim(0,89)
ax.set_xticks([])
ax.legend(loc='upper center',bbox_to_anchor=(.36,-.06),frameon=False,ncol=2,fontsize=9,handlelength=1.25)
bx.set_title('2    动态规划能让测试损失下降多少？',loc='left',pad=38,weight='bold',fontsize=12)
bx.text(0,1.101,'另一组 96 个状态，第 8 步相对改善，正数表示更好',transform=bx.transAxes,color='#496176',fontsize=9.5)
order=['unit','live','local','open','linear']
val=t.pivot(index='other',columns='task',values='rel').loc[order].values*100
sig=t.pivot(index='other',columns='task',values='holm').loc[order].values<.05
cmap=LinearSegmentedColormap.from_list('g',['#f5d2bb','#f2f5f7','#8ac6c1'])
bx.imshow(val,aspect='auto',norm=TwoSlopeNorm(vmin=-.2,vcenter=0,vmax=2.15),cmap=cmap)
bx.set_xticks(range(3),['Digits','Wisconsin','Diabetes'])
bx.xaxis.tick_top()
bx.set_yticks(y,['固定系数 1','实时最小方差','下一步损失','事先排定系数','仅平均曲率传播'])
for i in range(5):
    for j in range(3):
        x=val[i,j]
        text=(f'{x:+.3f}%' if abs(x)>=.0005 else '≈ 0')+(' *'if sig[i,j]else '')
        bx.text(j,i,text,ha='center',va='center',weight='bold' if sig[i,j]else 'normal')
for axx in (ax,bx):
    for s in axx.spines.values():s.set_visible(False)
    axx.tick_params(length=0,pad=7)
bx.tick_params(axis='x',pad=3,labelsize=9)
bx.text(.5,-.137,'*  15 项配对检验经 Holm 校正后 p < 0.05',ha='center',transform=bx.transAxes,color='#496176',fontsize=9)
fig.savefig(OUT/'overview.png',dpi=146,facecolor='white')
