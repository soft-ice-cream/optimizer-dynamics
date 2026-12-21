from report import np,pd,OUT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'font.size':10,'axes.unicode_minus':False,
           'text.color':'#18344c','axes.labelcolor':'#18344c','xtick.color':'#38516a','ytick.color':'#38516a'})
d=pd.read_csv(OUT/'sparse_errors.csv')
h=pd.read_csv(OUT/'sensitivity.csv')
q=h[(h.task==0)&(h.phase==0)].pivot(index='r',columns='method',values='test')
fig,(a,b)=plt.subplots(1,2,figsize=(12.5,4.8),gridspec_kw={'wspace':.27})
fig.subplots_adjust(left=.072,right=.975,bottom=.22,top=.80)
for ax in (a,b):
    for k in ['top','right','left']:ax.spines[k].set_visible(False)
    ax.spines['bottom'].set_color('#c8d3d9')
    ax.grid(axis='y',color='#dbe3ea',lw=.8,zorder=0)
    ax.tick_params(length=0,pad=7)
a.set_title('A     怎样选出影响临界步长的模态对？',loc='left',weight='bold',fontsize=13,pad=27)
a.text(0,1.042,'每个任务 4 个训练中期起点，额外保留 5% 的模态对',transform=a.transAxes,color='#55667a',fontsize=9.5)
labels=['仅能量','频差小','随机','激励强','激励与频差']
for j,(n,c,marker) in enumerate([('Digits','#125494','o'),('Wisconsin','#bd6429','s'),('Diabetes','#098177','^')]):
    vals=d.loc[j,['energy','near','random','drive','both']].values*100
    a.plot(np.arange(5),vals,lw=1.9,marker=marker,markersize=6,color=c,label=n,zorder=3)
a.set_yscale('log')
a.set_xlim(-.3,4.45);a.set_xticks(range(5),labels);a.set_ylim(.003,125)
a.set_yticks([.01,.1,1,10,100],['0.01','0.1','1','10','100'])
a.set_ylabel('临界步长平均高估比例（%，对数刻度）')
a.legend(ncol=3,loc='upper center',bbox_to_anchor=(.49,-.15),fontsize=9,frameon=False,handlelength=1.4)
b.set_title('B     用这些方向调动量，学得更好吗？',loc='left',weight='bold',fontsize=13,pad=27)
b.text(0,1.042,'Digits 从初始化训练 32 步，每条细线对应一个数据划分',transform=b.transAxes,color='#55667a',fontsize=9.5)
m=q[['shared','joint','curv','curvgain']]
x=np.arange(4)
for v in m.to_numpy():b.plot(x,v,color='#bdcbd7',alpha=.85,linewidth=1,zorder=2)
b.set_xlim(-.32,3.35);b.set_ylim(.405,.612);b.set_ylabel('平均测试交叉熵，越低越好')
b.set_xticks(x,['统一动量','随机稳定性\n选方向调动量','最大曲率\n选方向调动量','最大曲率\n只改方向步长'])
b.plot(x,m.mean(0),lw=2.4,color='#163953',zorder=4)
for i,v in enumerate(m.mean(0)):
    c=['#406681','#bd6429','#125494','#098177'][i]
    b.scatter(i,v,marker='o',s=85,c=c,edgecolor='white',lw=1.2,zorder=6)
    b.text(i,v+.009,'%.4f'%v,color=c,weight='bold',ha='center',zorder=7,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1.4))
fig.text(.975,.035,'右图为扩展步长网格的追加检验，未计入打分与投影开销。',ha='right',color='#55667a',fontsize=9)
fig.savefig(OUT/'result.png',dpi=155)
