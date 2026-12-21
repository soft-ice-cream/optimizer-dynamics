"""First matched pair from the nominal simulation. No search over examples."""
from physics import *
from matplotlib import pyplot as plt
from matplotlib import font_manager
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
else:plt.rcParams['font.family']=['Noto Sans CJK SC','sans-serif']
plt.rcParams.update({'axes.unicode_minus':False,'font.size':10.5,'text.color':'#1b3650',
                     'axes.labelcolor':'#496073','xtick.color':'#496073','ytick.color':'#496073'})
dr=drivers(SEEDS['nominal'],1024,'nominal')
a,r,y=observations(dr,0.)
h=history(a,r,0.)
u,v,l=conditional(h,a,0.,1)
z,w,k=conditional(h,a,0.,-1)
assert np.array_equal(a[:,0],a[:,1024]) and np.array_equal(l,k)
tt=(np.arange(T)-N+1)/FS
fig,axes=plt.subplots(3,1,figsize=(11.8,7.5),sharex=True)
fig.subplots_adjust(top=.81,bottom=.10,hspace=.47,left=.092,right=.95)
fig.text(.04,.925,'两条完全相同的辅助观测，能对应不同的隐藏响应',fontsize=19,weight='bold')
fig.text(.04,.875,'同一对模拟试次，辅助测点在中心。0 秒之后不再提供转动测量，载荷相关性可能反转。',color='#51667a',fontsize=11.5)
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.axvspan(0,3,color='#f5f1e9')
    ax.axvline(0,lw=1,color='#9c8565',ls='--')
    ax.grid(axis='y',color='#dfe6ec',lw=.7)
    ax.set_xlim(-2.95,3)
    ax.tick_params(length=0)
axes[0].plot(tt,a[:,0],lw=1.5,c='#4f6fa3')
axes[0].set_title('A   仍在采集的中心位移，两个工况的曲线重合',loc='left',fontsize=12.5,weight='bold')
axes[0].set_ylabel('辅助位移')
axes[1].set_title('B   实际转动响应，缺口内逐渐分离',loc='left',fontsize=12.5,weight='bold')
axes[1].plot(tt[:N],dr[1][:N,0],lw=1.6,c='#52687e')
axes[1].set_ylabel('转动分量')
for j,color,label in [(0,'#007d76','保持'),(1024,'#bf5931','反转')]:
    axes[1].plot(tt[N-1:],dr[1][N-1:,j],c=color,lw=1.8,label=label)
axes[1].legend(ncols=2,frameon=False,loc='lower left',bbox_to_anchor=(.74,1))
axes[2].set_title('C   两个候选估计分歧很大，但可见数据给它们的权重各为一半',loc='left',fontsize=12.5,weight='bold')
axes[2].plot(tt[:N],r[:,0],lw=1.3,color='#52687e')
for val,color in [(u,'#007d76'),(z,'#bf5931')]:
    axes[2].plot(tt[N:],val[:,0],c=color,lw=1.5,ls='--')
axes[2].plot(tt[N:],.5*(u[:,0]+z[:,0]),lw=2.1,c='#1b3650',label='等权混合')
axes[2].legend(frameon=False,loc='lower left',bbox_to_anchor=(.8,1))
axes[2].set_ylabel('测量与估计')
axes[2].set_xlabel('相对缺口起点的时间（秒）')
fig.savefig(ROOT/'同观测对照.png',dpi=135)
