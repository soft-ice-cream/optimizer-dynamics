"""Plot the local analytical limit and the two independent summaries. Needs a CJK font."""
from audit import read,OUT,ROOT,json,np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
faces={f.name for f in font_manager.fontManager.ttflist}
font=next(f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC','DejaVu Sans'] if f in faces)
ink='#142d42'; old='#425c7d';new='#008578';text='#42566a';grey='#d8e2ea';accent='#ba552f'
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':10,
    'axes.labelcolor':text,'xtick.color':text,'ytick.color':text,'text.color':ink,'axes.titlecolor':ink})
fig=plt.figure(figsize=(14,5.6),facecolor='white')
fig.text(.048,.91,'共振响应校正降低了训练噪声，总误差的改善仍难分辨',size=20,weight='bold')
fig.text(.048,.838,'左图核对连续平均方程的阶次。中、右图使用原 32 子步模拟器，扰动强度为 0.06。',size=11,color=text)
case=json.loads((ROOT/'mechanics'/'fifth.json').read_text())['cases'][1]
u=read('summary')
def row(i,j,m='anti'):
    return next(r for r in u if r['method']==m and int(r['train'])==i and int(r['test'])==j)
def panel(x,w,title):
    ax=fig.add_axes([x,.235,w,.46])
    ax.set_title(title,loc='left',pad=16,size=12,weight='bold')
    ax.spines[['top','left','right']].set_visible(False)
    ax.spines['bottom'].set_color(grey)
    ax.tick_params(length=0,pad=5)
    ax.set_axisbelow(True)
    return ax
a=panel(.068,.24,'01    独立时钟下的三矩条件方差迹')
t=1.e3*np.array([v['T'] for v in case['fine']])
for j,col,name in [(0,old,'旧方法'),(1,new,'反射校正')]:
    y=np.array([v['trace'][j] for v in case['fine']])
    a.loglog(t,y,'o-',lw=2.2,ms=5,color=col)
    a.text(2.48 if j==0 else 40,y[0]*.88 if j==0 else 8.e-12,
           name+'   %.2f 阶'%case['fine_slope_last3'][j],color=col,
           weight='bold',va='top',ha='left' if j==0 else 'right')
a.set_ylim(4.e-14,.0003)
a.set_yticks(10.**np.arange(-12,-3,2))
a.set_xticks(t,['40','20','10','5','2.5'])
a.tick_params(which='minor',bottom=False,left=False)
a.set_xlabel('慢时长 T  （$\\times 10^{-3}$）',labelpad=9)
a.grid(axis='y',color=grey,alpha=.65)
b=panel(.398,.225,'02    梯度方差迹降幅')
for i,name in enumerate(['标准','压力']):
    d=row(i,i);height=float(d['grad_gain'])*100
    b.barh(1-i,100,height=.37,color='#e8eef3')
    b.barh(1-i,height,height=.37,color=new)
    b.text(height+3,1-i,'%.1f%%'%height,weight='bold',va='center')
b.set_xlim(0,100);b.set_ylim(-.47,1.47)
b.set_yticks([1,0],['标准','压力']);b.set_xticks([0,50,100],['0','50%','100%'])
b.set_xlabel('同一起点，旧逐周期校正作对照',labelpad=9)
c=panel(.73,.24,'03    旧方法 MSE 减反射校正 MSE')
c.axvline(0,color='#758da3',ls='--')
for i,(tr,te) in enumerate([(0,0),(1,1),(0,1)]):
    d=row(tr,te)
    for k,j,col in [('noise',.115,new),('risk',-.115,accent)]:
        v,l,h=[float(d[k+p])*1.e6 for p in ('_drop','_lo','_hi')]
        c.errorbar(v,2-i+j,xerr=[[v-l],[h-v]],color=col,marker='o',lw=2,capsize=3,ms=5)
c.set_yticks([2,1,0],['标准','压力','迁移'])
c.set_xticks([-10,-5,0,5,10])
c.set_ylim(-.45,2.55);c.set_xlim(-14,12)
c.set_xlabel('绝对改善（$\\times 10^{-6}$），右侧为正',labelpad=9)
c.text(.13,.975,'训练噪声分量',color=new,transform=c.transAxes,va='top',weight='bold')
c.text(.64,.975,'直接总误差',color=accent,transform=c.transAxes,va='top',weight='bold')
fig.text(.048,.052,'阶次由最短三个时长拟合。右图横线为 12 个训练块的配对 95% t 区间，测试集固定。迁移指标准训练、压力测试。',color=text,size=10)
fig.savefig(OUT/'overview.png',dpi=160)
