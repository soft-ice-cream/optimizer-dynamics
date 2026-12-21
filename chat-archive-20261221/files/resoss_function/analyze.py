"""Pre-specified family, paired differences by data split."""
from train import *
from scipy.stats import t,binomtest
from collections import Counter
def table():
    a=[x for j in range(4)for x in load(f'final_{j}')]
    d={(int(x['task']),int(x['r']),x['method']):{k:float(v)for k,v in x.items()if k not in ['method','task','r']}for x in a}
    assert len(a)==len(d)==480
    return d
def paired(x,y):
    d=y-x
    n=len(x);se=d.std(ddof=1)/np.sqrt(n)
    w=int((d>0).sum());l=int((d<0).sum());m=d.mean()
    h=t.ppf(.975,n-1)*se
    return dict(mean=x.mean(),base_mean=y.mean(),gain=m,relative=m/y.mean(),low=m-h,high=m+h,win=w,loss=l,
              pt=2*t.sf(abs(m)/se,n-1) if se else float(m==0),
              ps=binomtest(w,w+l).pvalue if w+l else 1.)
def holm(main):
    for token in ('pt','ps'):
        prev=0.
        for i,v in enumerate(sorted(main,key=lambda q:q[token])):
            prev=min(1,max(prev,(len(main)-i)*v[token]))
            v[token+'_adj']=prev
    for v in main:
        s=np.sign(v['gain'])
        v['supported']=int(s)if s==np.sign(v['win']-v['loss'])and max(v['pt_adj'],v['ps_adj'])<.05 else 0
def analyze():
    d=table();res=[];main=[]
    for task in range(3):
        def col(name,k):return np.array([d[task,r,name][k] for r in range(20)])
        names=('loss','stat','train','runtime','scoring')
        for name in METHODS:
            x=dict(task=task,method=name,**{q:col(name,q).mean() for q in names},
                   med_loss=np.median(col(name,'loss')),lr=str(dict(Counter(col(name,'eta').tolist()))))
            res.append(x)
            print(task,name,*[round(x[k],6)for k in ['loss','med_loss','stat','train']],x['lr'])
        for a,b in [('finite',m)for m in ('uniform','shuffle','resid','norm','one','adam')]+[('phase','finite'),('phase','norm')]:
            main.append(dict(task=task,method=a,base=b,**paired(col(a,'loss'),col(b,'loss'))))
    assert len(main)==24
    holm(main)
    for v in main:print(v['task'],v['method'],v['base'],round(v['relative']*100,3),v['win'],v['loss'],v['supported'])
    save('primary',main);save('means',res)
def timing():
    """Serialized reruns, rotate algorithm order. No validation search, no save in timed region."""
    data=table()
    times=[]
    for task in range(3):
        for r in range(8):
            train,_,test=split(task,r)
            for name in METHODS[r:]+METHODS[:r]:
                ref=data[task,r,name]
                final,_=run(task,train,test,r,2,name,ref['eta'])
                assert np.isclose(final['loss'],ref['loss'],rtol=1e-9,atol=1.e-12)
                times.append(dict(task=task,r=r,method=name,seconds=final['runtime'],scoring=final['scoring']))
    save('timing',times)
    for task in range(3):
        print(task,*[round(1000*np.median([v['seconds']for v in times if v['task']==task and v['method']==name]),2)for name in METHODS])
if __name__=='__main__':
    if 'timing' in sys.argv:timing()
    else:analyze()
