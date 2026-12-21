"""Rebuild from archived results only."""
from physics import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
import csv,json
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
else:plt.rcParams['font.family']=['Noto Sans CJK SC','sans-serif']
ink='#182f45';soft='#51667a';teal='#087c73';blue='#3e68b3';amber='#c85b34'
plt.rcParams.update({'axes.unicode_minus':False,'font.size':10.5,'text.color':ink,'axes.labelcolor':soft,
                     'xtick.color':soft,'ytick.color':soft,'axes.titlecolor':ink})
def read(s):return list(csv.DictReader(open(OUT/(s+'.csv'),encoding='utf8')))
r=read('metrics')
lookup={(d['panel'],d['method'],float(d['pos'])):d for d in r}
def vals(k,field='gain',p='nominal'):
    return np.array([float(lookup[p,k,i][field]) for i in POS])
x=np.arange(6)
fig,ax=plt.subplots(2,2,figsize=(14,9.5))
fig.subplots_adjust(top=.79,wspace=.36,hspace=.63,left=.095,right=.965,bottom=.14)
fig.text(.046,.939,'在线状态估计     /     双自由度随机振动与结构实测',weight='bold',color=teal,fontsize=12)
fig.text(.045,.878,'辅助测点什么时候值得信任？',weight='bold',fontsize=23)
fig.text(.046,.842,'转动通道连续缺测。位置 0 的辅助测点只测平动，向端部移动后也能测到转动分量。',fontsize=11.5,color=soft)
def setup(a,title,axis='y'):
    a.set_title(title,loc='left',fontsize=13.5,weight='bold',pad=16)
    for sp in a.spines.values():sp.set_visible(False)
    a.tick_params(length=0,pad=5)
    a.set_axisbelow(True)
    a.grid(axis=axis,color='#dfe6ec',lw=.8)
def legend(a,n,y):
    a.legend(ncols=n,loc='upper center',bbox_to_anchor=(.5,y),frameon=False,fontsize=9.4,columnspacing=1.15,handlelength=1.55,handletextpad=.38)
def ticks(a):
    a.set_xticks(x,['中心 0','0.03','0.10','0.25','0.50','端部 1'])
    a.set_xlabel('测点位置（离散档位）')
a=ax[0,0]
setup(a,'A   已知工况与未知工况的差距')
for k,c,name in [('oracle',teal,'已知符号'),('mix50',blue,'贝叶斯混合'),('gru',soft,'原始 GRU'),('old',amber,'沿用旧关系')]:
    a.plot(x,vals(k),'-o',color=c,lw=2,ms=5,label=name)
a.set_ylim(-80,94)
a.axhline(0,lw=1,color='#8292a5')
a.set_ylabel('相对开环的误差降幅（%）')
ticks(a)
legend(a,4,-.225)
a=ax[0,1]
setup(a,'B   分辨工况要付出多少误差代价')
d=[v for v in read('diagnostics') if v['panel']=='nominal' and v['part']=='all']
floor=np.array([float(v['oracle_floor']) for v in d])
cost=np.array([float(v['ambiguity']) for v in d])
a.bar(x,floor,color=teal,width=.61,label='符号已知时的估计误差')
a.bar(x,cost,bottom=floor,color='#e49756',width=.61,label='符号未知增加的误差')
for j,v in enumerate(d):
    a.text(j,floor[j]+cost[j]+.02,f"{100*float(v['accuracy']):.1f}%",ha='center',fontsize=10)
a.set_ylim(0,.90)
a.set_ylabel('均方误差（柱顶数字为工况识别率）')
ticks(a)
legend(a,2,-.225)
a=ax[1,0]
setup(a,'C   12 组未见参数下的重建表现',axis='x')
D={r['method']:float(r['mse']) for r in read('transfer') if r['split']=='test' and r['pos']=='all'}
order=['raw','mix50','candidate','evidence','grid','true_parameters']
for j,k in enumerate(order):
    xx=D[k]
    a.plot([.49,xx],[j,j],color='#dbe6ec',lw=4,solid_capstyle='round')
    a.scatter([xx],[j],s=70,color=[soft,soft,blue,blue,teal,teal][j],zorder=5)
    a.text(xx+.004,j,'%.4f'%xx,va='center',fontsize=10.2)
a.set_yticks(x,['原始 GRU','双工况滤波','加状态估计','再加似然证据','18 路滤波','给定真参数'])
a.set_xlim(.49,.635)
a.set_ylim(5.55,-.55)
a.set_xlabel('三个网络使用相同参数量，MSE 越低越好')
a=ax[1,1]
setup(a,'D   四层结构实测，试次之间改变测点')
real=json.loads((ROOT/'real'/'metrics.json').read_text())['results']['256']['bytrial']
for k,c,m,name in [('self_AR',soft,'o','仅自身历史'),('fixed',amber,'s','固定传递关系'),('local',teal,'D','缺口前重新估计')]:
    values=[real[str(j)][k] for j in (1,10,11,12)]
    a.plot(range(4),values,lw=1.9,c=c,marker=m,ms=6,label=name)
a.axvline(1.5,ls='--',lw=1,c='#8292a5')
a.set_yscale('log')
a.set_ylim(.002,65)
a.set_xticks(range(4),['试次 1','试次 10','试次 11','试次 12'])
a.set_yticks([.01,.1,1,10],['0.01','0.1','1','10'])
a.set_ylabel('能量归一化误差（对数轴）')
a.set_xlabel('前两次使用节点 29，后两次改用节点 26')
legend(a,3,-.22)
fig.text(.046,.027,'A、B 使用匹配的仿真参数。C 使用不同参数系统的独立测试。D 来自 ETH Zürich 与米兰理工大学的真实加速度记录，人工遮挡 512 ms。',fontsize=10.2,color=soft)
fig.savefig(ROOT/'辅助测点对照.png',dpi=135)
